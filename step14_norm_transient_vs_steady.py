# -*- coding: utf-8 -*-
"""
step14：公平对照 —— 归一化稳态 vs 归一化瞬态

【为什么必须做这个实验】
step9/10 得出「D 阵列模式 0.695 >> B 现有特征 0.548」，但这两组之间同时变了两个变量：
    ① 稳态幅度   vs 瞬态特征
    ② 归一化     vs 不归一化
两个变量一起动，就无法把 D 的领先归因于「稳态」。本脚本把变量拆开，只比【归一化后】的：

    G1  归一化幅度模式   amp_pat          (8维)    ← 稳态
    G2  归一化斜率模式   sl_pat           (8维)    ← 瞬态（老三样之一，单独用很差）
    G3  归一化波动模式   fluct_pat        (8维)    ← 瞬态（step11 里唯一亮点 0.833）
    G4  瞬态双模式       sl + fluct       (16维)   ← 瞬态全部模式化
    G5  三模式融合       amp + sl + fluct (24维)   ← 瞬态在幅度模式之上还有没有增量

【三个问题一次回答】
    Q1 归一化之后，稳态幅度模式还领先瞬态模式吗？        → 看 G1 vs G2/G3/G4
    Q2 归一化能救瞬态吗？（对比 step10 里未归一化的斜率 0.323） → 看 G2
    Q3 瞬态对幅度模式有没有增量价值？                      → 看 G5 - G1

【评估口径】
与 step10 完全一致（直接调用其函数，保证数字可比）：
    对角线 = 同位置内按日期 GroupKFold(5)
    跨位置 = 剔除「测试日期出现在训练集」的样本
因此 G1 的数值应当与 step10 的 D1 完全一致（同为 8 维 amp_pat），可作 sanity check。

【怎么跑】
PyCharm 里直接运行本文件，约 8~12 分钟。
先想快速确认能跑：把下面 QUICK 改成 True（约 2 分钟，结论不可用）。
跑完把【汇总】和【消融汇总】两张表贴给我。
"""
import os
import sys
import time
import csv
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# 复用 step10 的评估逻辑（6×6 矩阵、GroupKFold、剔除日期重叠）
import step10_fusion_ablation as s10

# 波动窗口与 step11 保持一致，保证与之前的 0.833 可比
FLUCT_START, FLUCT_END = 20.0, 120.0
FLUCT_ORDER = 2

QUICK = False      # True = 3 气体 × 4 位置，仅自检

if QUICK:
    GASES = s10.GASES_ALL[:3]
    POSITIONS = ["L1", "L3", "L4", "L6"]
else:
    GASES = s10.GASES_ALL
    POSITIONS = s10.POSITIONS_ALL


# ---------------- 提特征 ----------------
def extract(d):
    t = d[:, 0] / 1000.0
    sp = d[:, 1:4]
    rb = d[:, 4:7]
    sens = d[:, 7:15]

    sp_t = sp.sum(axis=1)
    gas_on = sp_t > 0
    if gas_on.sum() < 10:
        return None

    ratio_series = rb[gas_on].sum(axis=1) / np.maximum(sp[gas_on].sum(axis=1), 1e-9)
    if float(np.median(ratio_series)) < s10.RATIO_MIN:
        return None

    bm = t < s10.BASE_WIN
    if bm.sum() < 10:
        return None
    R0 = sens[bm].mean(axis=0)
    R0 = np.where(R0 <= 0, 1.0, R0)
    rn = sens / R0

    # 用 8 路平均曲线定位峰值，统一窗口
    avg = rn.mean(axis=1)
    ip = int(np.argmax(avg))
    t_peak = float(t[ip])
    t_on = float(t[gas_on][0])
    w_start = max(t_on, t_peak - s10.SLOPE_WIN)
    w = (t >= w_start) & (t <= t_peak)

    fw = (t >= t_on + FLUCT_START) & (t <= t_on + FLUCT_END)
    tt_f = t[fw]

    rel_amp = np.zeros(8)
    slope_rel = np.zeros(8)
    fluct = np.zeros(8)

    for j in range(8):
        curve = rn[:, j]
        peak = float(curve.max())
        rel_amp[j] = peak - 1.0

        if w.sum() > 5:
            slope_rel[j] = np.polyfit(t[w], curve[w], 1)[0]

        if fw.sum() > 20:
            seg = curve[fw]
            trend = np.polyval(np.polyfit(tt_f, seg, FLUCT_ORDER), tt_f)
            fluct[j] = float(np.std(seg - trend))       # 去趋势残差标准差

    def pattern(v):
        """通道份额归一化：消掉整体强度（浓度/漂移），只留选择性指纹"""
        v = np.maximum(v, 0.0)
        s = v.sum()
        return v / s if s > 1e-9 else np.zeros(8)

    amp_pat = pattern(rel_amp)
    sl_pat = pattern(slope_rel)
    fl_pat = pattern(fluct)

    return dict(
        G1=amp_pat,
        G2=sl_pat,
        G3=fl_pat,
        G4=np.concatenate([sl_pat, fl_pat]),
        G5=np.concatenate([amp_pat, sl_pat, fl_pat]),
    )


# ---------------- 评估 ----------------
def run_matrix(vec_key, tag, pos_idx, feats, labels, days, verbose=True):
    """复用 step10 的 6×6 逻辑，但位置列表用本脚本的 POSITIONS"""
    if verbose:
        print("\n" + "=" * 100)
        print(f"【6×6 跨位置矩阵 · {tag}】")
        print("=" * 100)
        print("训练\\测试 " + "".join(f"{p:>9s}" for p in POSITIONS))

    mat = np.full((len(POSITIONS), len(POSITIONS)), np.nan)
    total_drop = 0

    for i, tr_pos in enumerate(POSITIONS):
        line = f"{tr_pos:>8s} "
        for j, te_pos in enumerate(POSITIONS):
            tr_idx = pos_idx[tr_pos]
            te_idx = pos_idx[te_pos]
            if not tr_idx or not te_idx:
                line += f"{'-':>9s}"
                continue
            if i == j:
                acc, _, _ = s10.eval_same_position(tr_idx, vec_key, feats, labels, days)
            else:
                acc, _, dr = s10.eval_cross_position(tr_idx, te_idx, vec_key, feats, labels, days)
                total_drop += dr
            mat[i, j] = acc
            line += f"{acc:9.3f}" if not np.isnan(acc) else f"{'-':>9s}"
        if verbose:
            print(line)

    if verbose:
        print(f"\n  为防止日期泄漏，共剔除 {total_drop} 条测试样本")
    return mat


def grand(m, exclude_diag=True):
    v = [m[i, j] for i in range(len(POSITIONS)) for j in range(len(POSITIONS))
         if (not exclude_diag) or i != j]
    v = np.array([x for x in v if not np.isnan(x)])
    return v.mean() if len(v) else np.nan


def diag_mean(m):
    v = np.array([m[i, i] for i in range(len(POSITIONS))])
    v = v[~np.isnan(v)]
    return v.mean() if len(v) else np.nan


def main():
    t0 = time.time()
    print("数据目录:", s10.ROOT)
    print(f"模式: {'QUICK 自检（结论不可用）' if QUICK else 'FULL 完整'}")
    print(f"气体 {len(GASES)} 种 × 位置 {len(POSITIONS)} 个")
    print("=" * 100)

    feats, labels, days, positions = [], [], [], []
    gas_id = {g: i for i, g in enumerate(GASES)}
    dropped = defaultdict(int)

    for gi, gas in enumerate(GASES):
        zpath = os.path.join(s10.ROOT, gas + ".zip")
        if not os.path.exists(zpath):
            print(f"[跳过] {gas}.zip 不存在")
            continue
        for pos in POSITIONS:
            files = s10.list_files(zpath, pos)
            if not files:
                continue
            for name in files:
                try:
                    out = extract(s10.read_data(zpath, name))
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
        print(f"[{gi+1:2d}/{len(GASES)}] {gas:22s} 累计 {len(feats)}")

    print("=" * 100)
    print(f"有效样本 {len(feats)} 条；剔除: {dict(dropped) if dropped else '无'}")
    print(f"读取耗时 {time.time()-t0:.1f} 秒")

    pos_idx = defaultdict(list)
    for i, p in enumerate(positions):
        pos_idx[p].append(i)
    print("各位置样本数: " + "  ".join(f"{p}={len(pos_idx[p])}" for p in POSITIONS))

    # ---- 跑矩阵 ----
    mG1 = run_matrix("G1", "G1. 归一化幅度模式（8维，稳态）", pos_idx, feats, labels, days)
    mG5 = run_matrix("G5", "G5. 三模式融合（24维）", pos_idx, feats, labels, days)
    mG2 = run_matrix("G2", "G2. 归一化斜率模式（8维，瞬态）", pos_idx, feats, labels, days, verbose=False)
    mG3 = run_matrix("G3", "G3. 归一化波动模式（8维，瞬态）", pos_idx, feats, labels, days, verbose=False)
    mG4 = run_matrix("G4", "G4. 瞬态双模式（16维）", pos_idx, feats, labels, days, verbose=False)

    # ---- 汇总 ----
    rows = [
        ("G1", "归一化幅度模式", 8, "稳态", mG1),
        ("G2", "归一化斜率模式", 8, "瞬态", mG2),
        ("G3", "归一化波动模式", 8, "瞬态", mG3),
        ("G4", "瞬态双模式", 16, "瞬态", mG4),
        ("G5", "三模式融合", 24, "融合", mG5),
    ]

    print("\n" + "=" * 88)
    print("【汇总：跨位置（不含对角线）】")
    print(f"{'组':<5s}{'说明':<18s}{'维度':>6s}{'类型':>8s}{'跨位置':>10s}{'对角线':>10s}")
    print("-" * 88)
    for tag, desc, dim, kind, m in rows:
        print(f"{tag:<5s}{desc:<18s}{dim:>6d}{kind:>8s}{grand(m):>10.3f}{diag_mean(m):>10.3f}")
    print("-" * 88)
    print(f"参照  step10 D1 = 8 维 amp_pat，应与 G1 完全一致（约 0.690）")
    print(f"参照  step10 B  = 未归一化 24 维（含斜率 0.323），约 0.548")
    print("=" * 88)

    print("\n【按测试位置平均（不含对角线）】")
    print(f"{'测试位置':>8s}{'G1幅度模式':>12s}{'G2斜率模式':>12s}{'G3波动模式':>12s}{'G4瞬态双':>11s}{'G5融合':>9s}")
    print("-" * 76)
    for j, p in enumerate(POSITIONS):
        def col(m):
            v = np.array([m[i, j] for i in range(len(POSITIONS)) if i != j])
            v = v[~np.isnan(v)]
            return v.mean() if len(v) else np.nan
        print(f"{p:>8s}{col(mG1):>12.3f}{col(mG2):>12.3f}{col(mG3):>12.3f}{col(mG4):>11.3f}{col(mG5):>9.3f}")

    # ---- 直接回答三个问题 ----
    g1, g2, g3, g4, g5 = [grand(m) for m in (mG1, mG2, mG3, mG4, mG5)]
    print("\n" + "=" * 88)
    print("【三个问题的答案】")
    print("-" * 88)
    best_T = max(g2, g3, g4)
    print(f"Q1 归一化后，稳态幅度模式 vs 最强瞬态模式 : {g1:.3f} vs {best_T:.3f}"
          f"  ->  {'稳态仍领先 ' + format(g1-best_T, '+.3f') if g1 >= best_T else '瞬态反超 ' + format(g1-best_T, '+.3f')}")
    print(f"Q2 归一化后的斜率模式: {g2:.3f}"
          f"  ->  参照 step11 同位置口径未归一化斜率约 0.323（跨位置口径无单独对照，仅作数量级参考）")
    inc = g5 - g1
    verdict = ("有实质增量" if inc > 0.02 else
               ("无实质增量（差值在噪声范围内）" if abs(inc) <= 0.02 else "反而变差"))
    print(f"Q3 瞬态对幅度模式的增量（G5 - G1）: {inc:+.3f}  ->  {verdict}")
    print("    判定阈值：|差值| <= 0.02 视为噪声（6×6 矩阵单格波动可达 ±0.10，均值差 1~2 点无意义）")
    print("=" * 88)

    print("\n【位置鲁棒性：对角线(同位置) - 跨位置 = 掉幅，越小越抗位置/时间变化】")
    for tag, desc, dim, kind, m in rows:
        d, c = diag_mean(m), grand(m)
        print(f"  {tag} {desc:<18s}  {d:.3f} - {c:.3f} = {d-c:+.3f}")

    # ---- 导出 CSV ----
    out_csv = os.path.join(HERE, "step14_结果.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        for tag, desc, dim, kind, m in rows:
            w.writerow([f"{tag} {desc} ({dim}维, {kind})"])
            w.writerow(["训练\\测试"] + POSITIONS)
            for i, p in enumerate(POSITIONS):
                w.writerow([p] + ["" if np.isnan(x) else f"{x:.4f}" for x in m[i]])
            w.writerow([])
    print(f"结果已导出: {out_csv}")
    print(f"总耗时 {time.time()-t0:.1f} 秒")
    print("\n请把【汇总】【按测试位置平均】【三个问题的答案】三块贴给我。")


if __name__ == "__main__":
    main()
