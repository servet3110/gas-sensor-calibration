# -*- coding: utf-8 -*-
"""
step29：把 L1–L5 的 20 个位置对全跑一遍 —— 看"三阶梯"是不是普遍成立

【为什么做这个】
step28 只跑了 3 对，其中最远的一对（L1↔L5）出现了很干净的阶梯：
    份额特征 0.327  →  一行均值平移 0.583  →  10 条标签 0.678
    对照：他们 w/o DANN 0.113，DATAL 0.581

但 3 对太少，可能是挑出来的。本脚本把 L1–L5 的【20 个有向位置对】全部跑一遍，
这样能得到两样东西：
    1. 每个位置对的阶梯，看是否随距离普遍成立
    2. 我们的 20 对平均值 —— 可与 DATAL 报的 80.99% 做同口径对照
       （口径仍有一处不同：他们逐时间点，我们逐试验，见下面"必须保留的说明"）

【口径】
600V（他们 6V）/ fan 060（3900 rpm）/ 10 类（CO 两个浓度合并）/ 只用 L1–L5
直接复用 step28 的缓存 `.cache_step28_full.pkl`，秒开。

【必须保留的说明（写论文时要带着）】
  1. 他们 1 Hz 降采样后逐时间点/窗口分类（每域约 3000 条），我们逐试验（每域约 200 条）。
     时间点高度相关，他们的准确率天然偏高，两套平均值不能等价比较。
  2. 我们的跨位置测试集剔除「日期出现在源域」的样本。
  3. 我们只用板 5 的 8 路传感器。

【怎么跑】
QUICK = True 先跑通（3 气体 × 4 位置 × 少量对，约 1 分钟）。
改 False 完整约 10~15 分钟（20 对 × 5 折 × 5 种方法）。
跑完把【主表】【按距离汇总】【总平均】三块贴回来。
"""
import os
import sys
import time
import pickle
import zipfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import step10_fusion_ablation as s10
import step14_norm_transient_vs_steady as s14
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", message=".*parallel.*delayed.*")

VOLT = "600V"
FAN = "060"
QUICK = False
SEED = 42
K_NN = 5
N_TRIAL_K = 3          # 每折重复抽样次数（20 对，控制总时长）
LAMBDA_CORAL = 1e-1

GAS_FILES = s10.GASES_ALL[:3] if QUICK else s10.GASES_ALL
POSITIONS = ["L1", "L3", "L4", "L6"] if QUICK else ["L1", "L2", "L3", "L4", "L5"]
PAIRS = [(a, b) for a in POSITIONS for b in POSITIONS if a != b][:2] if QUICK \
    else [(a, b) for a in POSITIONS for b in POSITIONS if a != b]


def cls_of(zip_gas):
    return "CO" if zip_gas.startswith("CO_") else zip_gas


def list_files(zpath, pos):
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist()
                 if f"/{pos}/" in n and not n.endswith("/")]
    return sorted([n for n in names
                   if f"board_setPoint_{VOLT}" in n and f"_fan_setPoint_{FAN}_" in n])


# ==================== 读数据（优先复用 step28 缓存） ====================
CKPT_MAIN = os.path.join(HERE, "cache/cache_step28_full.pkl")
CKPT = CKPT_MAIN if not QUICK else os.path.join(HERE, "cache/cache_step29_quick.pkl")

rec = None
if os.path.exists(CKPT):
    try:
        with open(CKPT, "rb") as f:
            rec = pickle.load(f)
        if not {p for p in POSITIONS} <= {r["pos"] for r in rec}:
            print("[缓存] 覆盖的位置不全，重新读数据")
            rec = None
    except Exception:
        rec = None

if rec is None:
    print(f"读数据中（{VOLT} / fan {FAN}，3~5 分钟）...")
    t0 = time.time()
    rec = []
    for gf in GAS_FILES:
        zpath = os.path.join(s10.ROOT, gf + ".zip")
        if not os.path.exists(zpath):
            continue
        for pos in POSITIONS:
            for name in list_files(zpath, pos):
                try:
                    out = s14.extract(s10.read_data(zpath, name))
                except Exception:
                    continue
                if out is None:
                    continue
                rec.append(dict(gas=cls_of(gf), pos=pos,
                                day=os.path.basename(name)[:8],
                                x=np.asarray(out["G1"], float)))
    print(f"读取耗时 {time.time() - t0:.1f} 秒，{len(rec)} 条")
    with open(CKPT, "wb") as f:
        pickle.dump(rec, f)
else:
    print(f"[缓存] 命中 {os.path.basename(CKPT)}，{len(rec)} 条样本")

X = np.array([r["x"] for r in rec], float)
POS = np.array([r["pos"] for r in rec])
GAS = np.array([r["gas"] for r in rec])
DAY = np.array([r["day"] for r in rec])
CLS = sorted(set(GAS.tolist()))
Y = np.array([CLS.index(g) for g in GAS])
N = len(rec)

print("=" * 104)
print(f"step29  L1–L5 全 20 对：三阶梯是否普遍成立")
print(f"口径：{VOLT} / fan {FAN} / {len(CLS)} 类 / G1 份额(8 维) / 试验级")
print(f"样本 {N} 条，位置 {sorted(set(POS.tolist()))}，共 {len(PAIRS)} 对")
print("=" * 104)


# ==================== 方法 ====================
def new_rf():
    return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)


def knn_pred(Xa, ya, Xb, k=K_NN):
    d = ((Xb[:, None, :] - Xa[None, :, :]) ** 2).sum(axis=2)
    k = min(k, len(Xa))
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    labs = ya[idx]
    out = np.empty(len(Xb), dtype=int)
    for i in range(len(Xb)):
        v, c = np.unique(labs[i], return_counts=True)
        out[i] = v[np.argmax(c)]
    return out


def cov_reg(X, rel=LAMBDA_CORAL):
    C = np.atleast_2d(np.cov(X, rowvar=False))
    d = C.shape[0]
    lam = rel * max(float(np.trace(C)) / d, 1e-12)
    return C + lam * np.eye(d)


def sqrtm_psd(C):
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-12)
    return (V * np.sqrt(w)) @ V.T


def coral_map(Xs, Xt, rel=LAMBDA_CORAL):
    ms, mt = Xs.mean(axis=0), Xt.mean(axis=0)
    Cs, Ct = cov_reg(Xs, rel), cov_reg(Xt, rel)
    A = np.linalg.inv(sqrtm_psd(Ct)) @ sqrtm_psd(Cs)
    return lambda Z: (Z - mt) @ A + ms


def sample_by_class(pool_y, k, m, rng):
    classes = np.array(sorted(set(pool_y.tolist())))
    if len(classes) == 0:
        return np.array([], dtype=int)
    m = min(m, len(classes))
    pick = rng.choice(classes, size=m, replace=False)
    base, rem = k // m, k - (k // m) * m
    quota = {int(c): base for c in pick}
    for c in rng.permutation(pick)[:rem]:
        quota[int(c)] += 1
    chosen = []
    for c in pick:
        idx = np.where(pool_y == c)[0]
        need = min(quota[int(c)], len(idx))
        if need > 0:
            chosen.extend(rng.choice(idx, size=need, replace=False).tolist())
    return np.array(sorted(set(chosen)), dtype=int)


# ==================== 主循环 ====================
ROWS = ["基线RF", "kNN", "均值-kNN", "CORAL-kNN", "k=10 RF"]
print("\n" + "=" * 104)
print("【主表】pooled 准确率（目标域按日期 5 折，adapt 与 eval 不重叠）")
print("=" * 104)
print(f"{'位置对':<10s}{'跨度':>5s}" + "".join(f"{r:>12s}" for r in ROWS) + f"{'样本':>7s}")
print("-" * 104)

res = {r: {} for r in ROWS}
gap_of = {}
t_start = time.time()

for (p, q) in PAIRS:
    tr = np.where(POS == p)[0]
    if len(tr) < 50:
        continue
    tr_days = set(DAY[tr].tolist())
    pool = np.array([i for i in range(N) if POS[i] == q and DAY[i] not in tr_days], dtype=int)
    if len(pool) < 60:
        continue

    days = sorted(set(DAY[pool].tolist()))
    n_fold = min(5, len(days))
    if n_fold < 2:
        continue
    fold_of_day = {d: i % n_fold for i, d in enumerate(days)}

    Xs, ys = X[tr], Y[tr]
    correct = {r: 0.0 for r in ROWS}
    total = 0

    for f in range(n_fold):
        m_te = np.array([fold_of_day[DAY[i]] == f for i in pool])
        te, ad = pool[m_te], pool[~m_te]
        if len(te) < 10 or len(ad) < 20:
            continue
        Xte, yte, Xad = X[te], Y[te], X[ad]
        total += len(te)

        clf = new_rf(); clf.fit(Xs, ys)
        correct["基线RF"] += int((clf.predict(Xte) == yte).sum())
        correct["kNN"] += int((knn_pred(Xs, ys, Xte) == yte).sum())

        shift = Xad.mean(axis=0) - Xs.mean(axis=0)
        correct["均值-kNN"] += int((knn_pred(Xs, ys, Xte - shift) == yte).sum())

        try:
            mp = coral_map(Xs, Xad)
            correct["CORAL-kNN"] += int((knn_pred(Xs, ys, mp(Xte)) == yte).sum())
        except Exception:
            pass

        rng = np.random.default_rng(SEED + f)
        accs = []
        for _ in range(N_TRIAL_K):
            ch = sample_by_class(Y[ad], 10, 10, rng)
            if len(ch) < 5:
                continue
            Xa = np.vstack([Xs, Xad[ch]])
            ya = np.concatenate([ys, Y[ad][ch]])
            c2 = new_rf(); c2.fit(Xa, ya)
            accs.append((c2.predict(Xte) == yte).mean())
        if accs:
            correct["k=10 RF"] += float(np.mean(accs)) * len(te)

    if total == 0:
        continue
    gap = abs(int(p[1]) - int(q[1]))
    print(f"{p}->{q:<7s}{gap:>5d}" + "".join(f"{correct[r] / total:>12.3f}" for r in ROWS)
          + f"{total:>7d}")
    for r in ROWS:
        res[r][(p, q)] = correct[r] / total
    gap_of[(p, q)] = gap

print("-" * 104)
print(f"（本表耗时 {time.time() - t_start:.0f} 秒）")

# ==================== 按距离汇总 ====================
print("\n" + "=" * 104)
print("【按位置跨度汇总】跨度 = |编号差|，数字越大表示两个位置离得越远")
print("=" * 104)
print(f"{'跨度':<8s}{'对数':>6s}" + "".join(f"{r:>12s}" for r in ROWS) + f"{'阶梯增量':>10s}")
print("-" * 104)
gaps = sorted(set(gap_of.values()))
for g in gaps:
    keys = [k for k, v in gap_of.items() if v == g]
    line = f"{g:<8d}{len(keys):>6d}"
    vals = {}
    for r in ROWS:
        v = [res[r][k] for k in keys if k in res[r]]
        vals[r] = float(np.mean(v)) if v else np.nan
        line += f"{vals[r]:>12.3f}" if vals[r] == vals[r] else f"{'-':>12s}"
    inc = vals["k=10 RF"] - vals["基线RF"]
    line += f"{inc:>+10.3f}" if inc == inc else f"{'-':>10s}"
    print(line)

# ==================== 总平均，与他们对照 ====================
print("\n" + "=" * 104)
print("【总平均】20 对平均，可与 DATAL 的 80.99% 做同口径对照（颗粒度差异见文首说明）")
print("=" * 104)
means = {}
for r in ROWS:
    v = list(res[r].values())
    means[r] = float(np.mean(v)) if v else np.nan
    print(f"  {r:<12s}{means[r]:>8.3f}")

print(f"\n  对方（Sens. Actuators B 2026, 454:139594，20 对平均）：")
print(f"    DATAL（对抗域适应）      0.8099")
print(f"    BDA                       0.7063")
print(f"    JDA                       0.7031")
print(f"    Transformer               0.6074")
print(f"    GFK                       0.5889")
print(f"    TCN                       0.5612")
print(f"    Bi-LSTM                   0.5266")

if means["基线RF"] == means["基线RF"]:
    print(f"\n  我们 基线RF      {means['基线RF']:.3f}   (对方 w/o DANN 未报平均，L1→L5 为 0.113)")
    print(f"  我们 均值-kNN    {means['均值-kNN']:.3f}")
    print(f"  我们 k=10 RF     {means['k=10 RF']:.3f}")

    print("\n" + "-" * 104)
    print("【判读】")
    print("-" * 104)
    d1 = means["均值-kNN"] - 0.8099
    d2 = means["k=10 RF"] - 0.8099
    print(f"  均值平移 vs DATAL   {d1:+.3f}")
    print(f"  k=10 标签 vs DATAL  {d2:+.3f}")
    if d2 > 0:
        print("  -> 20 对平均上，10 条标签仍高于对方 SOTA。这是最强的一条证据。")
    elif d1 > -0.10:
        print("  -> 10 条标签略低于对方 SOTA，但均值平移已接近；说明差距来自『对齐』而非『标签』。")
    else:
        print("  -> 明显落后。说明逐试验评估比逐时间点难得多，需在论文中明确声明不可比。")

    print("\n  再看阶梯是否随距离单调（跨度 1 → 4）：")
    for g in gaps:
        keys = [k for k, v in gap_of.items() if v == g]
        b = float(np.mean([res["基线RF"][k] for k in keys]))
        m = float(np.mean([res["均值-kNN"][k] for k in keys]))
        kk = float(np.mean([res["k=10 RF"][k] for k in keys]))
        print(f"    跨度 {g}: 基线 {b:.3f} → 均值平移 {m:.3f} → 加 10 标签 {kk:.3f}"
              f"   (标签增量 {kk - b:+.3f})")
    print("\n  若『跨度越大、基线越低、标签增量越大』，则说明：")
    print("    位置越远，无适配的特征越不可用，而少量标签的价值越高 —— 这就是本文的核心论点。")
print("=" * 104)
