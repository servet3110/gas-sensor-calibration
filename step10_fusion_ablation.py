# -*- coding: utf-8 -*-
"""
跨位置泛化 v4：融合 + 消融（在 step9 基础上）

保留 step8 的两个 bug 修复：
  1) 对角线：同位置内按日期留出（GroupKFold），不是训练集=测试集
  2) 泄漏：测试集中「日期出现在训练集里」的样本一律剔除

八组特征：
  A. 只用电阻基线 R0（8 维）                            —— 作弊下限
  B. 现有：相对幅度 + 相对斜率 + 恢复时间（24 维）        —— 你原来的做法
  C. 时间形状归一化（24 维）                             —— 已验证无效，留作对照
  D. 阵列空间模式：响应模式(8)+斜率模式(8)+激活比例+恢复中位数（18 维）
  D1. 只用响应模式（8 维）                               —— 消融：阵列模式的主体
  D2. 响应模式 + 斜率模式（16 维）                        —— 消融：两种模式
  E. 融合：现有 24 + 阵列 18（42 维）                    —— 看能否再加分
  F. 精简：响应模式(8)+激活比例+恢复中位数（10 维）        —— 看能否用更少特征达到同效果

step9 已验证：D 组跨位置总体 0.695，比 B 组 0.548 高 14.7 点，
而 D 组对角线（同位置）与 B 基本持平 —— 位置不变特征成立。

这次要回答两个问题：
  ① 阵列模式里，是"响应模式"还是"斜率模式"在起作用？（消融）
  ② 把现有特征加回去会不会更好？（融合）

用法：
  QUICK = True   → 3 种气体 × 4 个位置（约 2 分钟），确认脚本能跑
  QUICK = False  → 完整 11 气体 × 6 位置（约 10~15 分钟）
"""
import os
import io
import csv
import time
import zipfile
import numpy as np
from collections import defaultdict

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score

# ================= 配置 =================
ROOT_CANDIDATES = [
    os.environ.get("GAS_DATA_DIR", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"),
    os.path.expanduser("~/Desktop/数据集"),
    "D:/72个传感器，11种气体数据集",
]
POSITIONS_ALL = ["L1", "L2", "L3", "L4", "L5", "L6"]
VOLT_TAG = "board_setPoint_500V"
FAN_TAG = "fan_setPoint_060"

SENS_COLS = list(range(48, 56))                 # 板5 八路传感器
SET_COLS = [3, 4, 5]                            # MFC 设定
RB_COLS = [6, 7, 8]                             # MFC 回读
NEED = [0] + SET_COLS + RB_COLS + SENS_COLS     # 共 13 列

GASES_ALL = [
    "Acetaldehyde_500", "Acetone_2500", "Ammonia_10000", "Benzene_200",
    "Butanol_100", "CO_1000", "CO_4000", "Ethylene_500",
    "Methane_1000", "Methanol_200", "Toluene_200",
]

BASE_WIN = 20.0         # 基线窗口（前 20 秒）
SLOPE_WIN = 30.0        # 峰值前 30 秒内拟合斜率
RATIO_MIN = 0.10        # MFC 回读/设定 低于此值判为气路故障，剔除
N_SPLITS = 5            # 对角线（同位置按日期留出）折数
SEED = 42

# ---- 快速自检模式：True = 小样本验证用，False = 正式跑 ----
QUICK = False
if QUICK:
    GASES = GASES_ALL[:3]
    POSITIONS = ["L1", "L3", "L4", "L6"]
else:
    GASES = GASES_ALL
    POSITIONS = POSITIONS_ALL
# ========================================

ROOT = next((p for p in ROOT_CANDIDATES
             if p and os.path.exists(os.path.join(p, "CO_1000.zip"))), ROOT_CANDIDATES[1])


# ---------------- 读数据 ----------------
def list_files(zpath, pos):
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist()
                 if f"/{pos}/" in n and not n.endswith("/")]
    return sorted([n for n in names if VOLT_TAG in n and FAN_TAG in n])


def read_data(zpath, name):
    with zipfile.ZipFile(zpath) as z:
        txt = z.read(name).decode("utf-8", errors="ignore")
    return np.loadtxt(io.StringIO(txt), usecols=NEED)


# ---------------- 提特征 ----------------
def extract(d):
    """返回 dict，含三组特征 + 诊断信息；异常返回 None"""
    t = d[:, 0] / 1000.0
    sp = d[:, 1:4]
    rb = d[:, 4:7]
    sens = d[:, 7:15]

    sp_t = sp.sum(axis=1)
    gas_on = sp_t > 0
    if gas_on.sum() < 10:
        return None

    ratio_series = rb[gas_on].sum(axis=1) / np.maximum(sp[gas_on].sum(axis=1), 1e-9)
    ratio_med = float(np.median(ratio_series))
    if ratio_med < RATIO_MIN:
        return None

    # 基线（前 20 秒）
    bm = t < BASE_WIN
    if bm.sum() < 10:
        return None
    R0 = sens[bm].mean(axis=0)
    R0 = np.where(R0 <= 0, 1.0, R0)
    rn = sens / R0                     # 相对响应 R/R0

    # 用 8 路平均曲线定位峰值（稳健），统一窗口
    avg = rn.mean(axis=1)
    ip = int(np.argmax(avg))
    t_peak = float(t[ip])
    t_on = float(t[gas_on][0])
    w_start = max(t_on, t_peak - SLOPE_WIN)
    w = (t >= w_start) & (t <= t_peak)

    rel_amp = np.zeros(8)      # 相对幅度（B）
    slope_rel = np.zeros(8)    # 相对斜率（B）
    rec_time = np.zeros(8)     # 恢复时间（B/C）
    shape_slope = np.zeros(8)  # 形状归一化斜率（C）

    for j in range(8):
        curve = rn[:, j]
        peak_j = float(curve.max())
        rel_amp[j] = peak_j - 1.0

        if w.sum() > 5:
            slope_rel[j] = np.polyfit(t[w], curve[w], 1)[0]

        # 形状归一化：峰值归 1（消掉幅度差异）
        if peak_j > 1e-6:
            shape = curve / peak_j
            if w.sum() > 5:
                shape_slope[j] = np.polyfit(t[w], shape[w], 1)[0]

        # 恢复时间：从峰值降到 (1+peak)/2 的时间
        ipj = int(np.argmax(curve))
        target = (1.0 + peak_j) / 2.0
        after = np.where(curve[ipj:] <= target)[0]
        rec_time[j] = (t[ipj + after[0]] - t[ipj]) if len(after) else 0.0

    t_peak_rel = np.full(8, t_peak - t_on)     # 供气→峰值延迟（C，8 路同值）

    # ---- D 组：阵列空间模式（消掉位置缩放，保留"哪个传感器敏感"的指纹）----
    amp_pos = np.maximum(rel_amp, 0.0)
    amp_sum = amp_pos.sum()
    amp_pat = amp_pos / amp_sum if amp_sum > 1e-9 else np.zeros(8)

    sl_pos = np.maximum(slope_rel, 0.0)
    sl_sum = sl_pos.sum()
    sl_pat = sl_pos / sl_sum if sl_sum > 1e-9 else np.zeros(8)

    n_active = np.array([float((rel_amp > 0.05).sum()) / 8.0])   # 被激活的传感器比例
    rec_med = np.array([float(np.median(rec_time))])             # 恢复时间中位数

    vecA = R0.copy()
    vecB = np.concatenate([rel_amp, slope_rel, rec_time])
    vecC = np.concatenate([shape_slope, rec_time, t_peak_rel])
    vecD = np.concatenate([amp_pat, sl_pat, n_active, rec_med])

    # ---- 消融 + 融合 ----
    vecD1 = amp_pat.copy()                            # 只用响应模式（8 维）
    vecD2 = np.concatenate([amp_pat, sl_pat])          # 两种模式（16 维）
    vecE = np.concatenate([vecB, vecD])                # 现有特征 + 阵列模式（42 维）
    vecF = np.concatenate([amp_pat, n_active, rec_med])  # 简化版：响应模式 + 2 个标量（10 维）

    return dict(A=vecA, B=vecB, C=vecC, D=vecD,
                D1=vecD1, D2=vecD2, E=vecE, F=vecF,
                ratio=ratio_med, t_peak=t_peak, t_on=t_on)


# ---------------- 评估 ----------------
def rf():
    return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)


def eval_same_position(idx, vec_key, feats, labels, days):
    """对角线：同位置内按日期 5 折（GroupKFold）"""
    if len(idx) < 10:
        return np.nan, 0, 0
    X = np.array([feats[i][vec_key] for i in idx])
    y = np.array([labels[i] for i in idx])
    g = np.array([days[i] for i in idx])
    n_splits = min(N_SPLITS, len(set(g)))
    if n_splits < 2:
        return np.nan, 0, 0
    gkf = GroupKFold(n_splits=n_splits)
    yt, yp = [], []
    for tr, te in gkf.split(X, y, g):
        clf = rf()
        clf.fit(X[tr], y[tr])
        yp.extend(clf.predict(X[te]))
        yt.extend(y[te])
    return accuracy_score(yt, yp), len(idx), 0


def eval_cross_position(train_idx, test_idx, vec_key, feats, labels, days):
    """跨位置：剔除测试集中与训练集同日期的样本（防泄漏）"""
    train_days = {days[i] for i in train_idx}
    test_idx2 = [i for i in test_idx if days[i] not in train_days]
    dropped = len(test_idx) - len(test_idx2)
    if len(train_idx) < 10 or len(test_idx2) < 5:
        return np.nan, len(train_idx), dropped
    Xtr = np.array([feats[i][vec_key] for i in train_idx])
    ytr = np.array([labels[i] for i in train_idx])
    Xte = np.array([feats[i][vec_key] for i in test_idx2])
    yte = np.array([labels[i] for i in test_idx2])
    clf = rf()
    clf.fit(Xtr, ytr)
    return accuracy_score(yte, clf.predict(Xte)), len(train_idx), dropped


def run_matrix(vec_key, tag, pos_idx, feats, labels, days, verbose=True):
    if verbose:
        print("\n" + "=" * 104)
        print(f"【6×6 跨位置矩阵 · {tag}】")
        print("=" * 104)
        print("训练\\测试 " + "".join(f"{p:>9s}" for p in POSITIONS))
    mat = np.full((len(POSITIONS), len(POSITIONS)), np.nan)
    drop_info = {}

    for i, tr_pos in enumerate(POSITIONS):
        tr_idx = pos_idx[tr_pos]
        line = f"{tr_pos:>8s} "
        for j, te_pos in enumerate(POSITIONS):
            te_idx = pos_idx[te_pos]
            if not tr_idx or not te_idx:
                line += f"{'-':>9s}"
                continue
            if i == j:
                acc, _, _ = eval_same_position(tr_idx, vec_key, feats, labels, days)
            else:
                acc, _, dr = eval_cross_position(tr_idx, te_idx, vec_key, feats, labels, days)
                drop_info[(tr_pos, te_pos)] = dr
            mat[i, j] = acc
            line += f"{acc:9.3f}" if not np.isnan(acc) else f"{'-':>9s}"
        if verbose:
            print(line)

    if verbose:
        print("\n  按「测试位置」平均（不含对角线）：")
        for j, te_pos in enumerate(POSITIONS):
            col = np.array([mat[i, j] for i in range(len(POSITIONS)) if i != j])
            col = col[~np.isnan(col)]
            if len(col):
                print(f"    {te_pos}: {col.mean():.3f}   (最好 {col.max():.3f}, 最差 {col.min():.3f})")

        print("\n  对角线（同位置、按日期留出）:")
        for i, p in enumerate(POSITIONS):
            v = mat[i, i]
            print(f"    {p}: {v:.3f}" if not np.isnan(v) else f"    {p}: -")

        total_drop = sum(drop_info.values())
        if total_drop:
            print(f"\n  为防止日期泄漏，共剔除 {total_drop} 条测试样本（训练/测试日期重叠的）")
    else:
        print(f"  [已完成] {tag}")
    return mat


def main():
    t0 = time.time()
    print("数据目录:", ROOT)
    print(f"模式: {'QUICK 快速自检' if QUICK else 'FULL 完整'}")
    print(f"气体 {len(GASES)} 种 × 位置 {len(POSITIONS)} 个")
    print("=" * 104)

    feats, labels, days, positions = [], [], [], []
    gas_id = {g: i for i, g in enumerate(GASES)}
    dropped = defaultdict(int)

    for gi, gas in enumerate(GASES):
        zpath = os.path.join(ROOT, gas + ".zip")
        if not os.path.exists(zpath):
            print(f"[跳过] {gas}.zip 不存在")
            continue
        for pos in POSITIONS:
            files = list_files(zpath, pos)
            if not files:
                print(f"  [缺数据] {gas} @ {pos}")
                continue
            for name in files:
                try:
                    d = read_data(zpath, name)
                    out = extract(d)
                except Exception:
                    dropped["读取失败"] += 1
                    continue
                if out is None:
                    dropped["MFC异常/太短"] += 1
                    continue
                feats.append(out)
                labels.append(gas_id[gas])
                days.append(os.path.basename(name)[:8])
                positions.append(pos)
        print(f"[{gi+1:2d}/{len(GASES)}] {gas:22s} 累计样本 {len(feats)}")

    print("=" * 104)
    print(f"有效样本 {len(feats)} 条；剔除: {dict(dropped) if dropped else '无'}")
    print(f"读取耗时 {time.time()-t0:.1f} 秒")

    # 类别 × 位置 覆盖
    print("\n【类别 × 位置 覆盖】")
    cover = {(labels[i], positions[i]) for i in range(len(feats))}
    for g, gi in gas_id.items():
        line = f"  {g:22s}"
        for p in POSITIONS:
            line += "   Y" if (gi, p) in cover else "   x"
        print(line)

    pos_idx = defaultdict(list)
    for i, p in enumerate(positions):
        pos_idx[p].append(i)

    # 每位置样本数
    print("\n【各位置样本数】")
    for p in POSITIONS:
        print(f"  {p}: {len(pos_idx[p])}")

    # ---- 主对照组（打印矩阵）----
    mA = run_matrix("A", "A. 只用电阻基线 R0（8维，作弊下限）", pos_idx, feats, labels, days)
    mB = run_matrix("B", "B. 现有特征（相对幅度+相对斜率+恢复时间，24维）", pos_idx, feats, labels, days)
    mD = run_matrix("D", "D. 阵列空间模式（18维）", pos_idx, feats, labels, days)
    mE = run_matrix("E", "E. 融合：现有特征 + 阵列模式（42维）", pos_idx, feats, labels, days)
    mF = run_matrix("F", "F. 精简：响应模式 + 激活比例 + 恢复中位数（10维）", pos_idx, feats, labels, days)

    # ---- 消融（只报总体，不打印矩阵）----
    print("\n【消融：D 组内部各成分贡献】")
    mD1 = run_matrix("D1", "D1. 只用响应模式（8维）", pos_idx, feats, labels, days, verbose=False)
    mD2 = run_matrix("D2", "D2. 响应模式 + 斜率模式（16维）", pos_idx, feats, labels, days, verbose=False)
    mC = run_matrix("C", "C. 时间形状归一化（24维，已证明无效）", pos_idx, feats, labels, days, verbose=False)

    # 汇总
    print("\n" + "=" * 112)
    print("【汇总：按测试位置平均（不含对角线）】")
    print(f"{'测试位置':>8s}{'A基线':>8s}{'B现有':>8s}{'D阵列':>8s}{'E融合':>8s}{'F精简':>8s}{'D-A':>8s}{'E-D':>8s}")
    print("-" * 112)

    def col(m, j):
        v = np.array([m[i, j] for i in range(len(POSITIONS)) if i != j])
        v = v[~np.isnan(v)]
        return v.mean() if len(v) else np.nan

    for j, p in enumerate(POSITIONS):
        a, b, d, e, f = col(mA, j), col(mB, j), col(mD, j), col(mE, j), col(mF, j)
        print(f"{p:>8s}{a:8.3f}{b:8.3f}{d:8.3f}{e:8.3f}{f:8.3f}{d-a:+8.3f}{e-d:+8.3f}")

    def grand(m):
        v = [m[i, j] for i in range(len(POSITIONS)) for j in range(len(POSITIONS)) if i != j]
        v = np.array([x for x in v if not np.isnan(x)])
        return v.mean() if len(v) else np.nan

    ga, gb, gd, ge, gf = grand(mA), grand(mB), grand(mD), grand(mE), grand(mF)
    print("-" * 112)
    print(f"{'总体':>8s}{ga:8.3f}{gb:8.3f}{gd:8.3f}{ge:8.3f}{gf:8.3f}{gd-ga:+8.3f}{ge-gd:+8.3f}")
    print("=" * 112)

    print("\n【消融汇总（跨位置总体准确率）】")
    print(f"  A  只用基线 R0            : {ga:.3f}")
    print(f"  B  现有 24 特征            : {gb:.3f}")
    print(f"  C  时间形状归一化          : {grand(mC):.3f}")
    print(f"  D1 只用响应模式(8维)       : {grand(mD1):.3f}   ← 阵列模式的主体")
    print(f"  D2 响应+斜率模式(16维)     : {grand(mD2):.3f}")
    print(f"  D  完整阵列模式(18维)      : {gd:.3f}")
    print(f"  E  现有+阵列模式(42维)     : {ge:.3f}")
    print(f"  F  精简版(10维)            : {gf:.3f}")
    print("=" * 112)

    # 对角线汇总
    print("【对角线（同位置、按日期留出）】")
    print(f"{'位置':>6s}{'A':>8s}{'B':>8s}{'D':>8s}{'E':>8s}{'F':>8s}")
    for i, p in enumerate(POSITIONS):
        vals = [mA[i, i], mB[i, i], mD[i, i], mE[i, i], mF[i, i]]
        line = f"{p:>6s}" + "".join(("     -  " if np.isnan(v) else f"{v:8.3f}") for v in vals)
        print(line)
    print("=" * 112)

    # 导出 CSV
    out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "跨位置结果_v3.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        for tag, m in [("A基线", mA), ("B现有", mB), ("C时间形状", mC),
                       ("D阵列模式", mD), ("D1响应模式", mD1), ("D2双模式", mD2),
                       ("E融合", mE), ("F精简", mF)]:
            w.writerow([tag])
            w.writerow(["训练\\测试"] + POSITIONS)
            for i, p in enumerate(POSITIONS):
                w.writerow([p] + ["" if np.isnan(x) else f"{x:.4f}" for x in m[i]])
            w.writerow([])
    print(f"结果已导出: {out_csv}")
    print(f"总耗时 {time.time()-t0:.1f} 秒")
    print("\n请把【汇总】+【消融汇总】+【对角线】三张表发我。")


if __name__ == "__main__":
    main()
