# -*- coding: utf-8 -*-
"""
step33：给 k=10 的三列配上误差棒 —— 抽样次数 2 → 8，并做配对比较

【要解决的问题】
step30 的结果里有两个差值是"悬空"的：
    SHARE k10 = 0.839
    RAW   k10 = 0.806   （差 3.3 点）
    BOTH  k10 = 0.890   （比 SHARE 高 5.1 点）
但每折只抽了 2 次 10 条样本，估不出"换一批样本会飘多少"，
所以 3.3 和 5.1 这两个差值目前无法判断真假。

【做法】
1. 抽样次数 2 → 8（每对每折抽 8 次不同的 10 条样本）
2. **配对比较**：同一次抽样下，三个特征用的是同一批 10 条样本（随机种子固定），
   因此可以逐次相减，把"抽到哪 10 条"这个共同因素消掉，只留特征差异。
   这比比较两个独立平均值灵敏得多。
3. 报告三样东西：
   · 每个特征的平均 ± 标准误（跨 20 对）
   · **单次抽样的抖动**（同一对、同一折内，8 次抽样之间的标准差）← 这就是"噪声有多大"
   · 配对差值 ± 95% 置信区间，以及 t 值（df=19，t_crit=2.093）

【判据（先定）】
  配对差值的 95% 置信区间**不跨 0** → 差异显著，可以写。
  跨 0                                  → 差异落在噪声里，不能写。

【口径】
600V / fan 060 / 10 类 / L1–L5 / 20 个有向对 / 目标域按日期 5 折
特征 SHARE(8维) / RAW(8维) / BOTH(16维)，分类器 RandomForest(300)
直接复用 step30 缓存 `.cache_step30_full.pkl`，不重读数据。

【时间】20 对 × 5 折 × 8 次 × 3 特征 = 2400 次森林训练，约 12~20 分钟。
        嫌慢可把 N_TRIAL 改成 5（约 8~12 分钟），但置信区间会变宽。
【怎么跑】QUICK=True 先跑通；False 跑完整版。跑完把三块结果贴回来。
"""
import os
import sys
import time
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "cache/cache_step30_full.pkl")
if not os.path.exists(CKPT):
    print("缺少 step30 缓存，请先跑 step30（QUICK=False）。")
    sys.exit(0)

warnings.filterwarnings("ignore", message=".*parallel.*delayed.*")

QUICK = False
SEED = 42
N_TRIAL = 3 if QUICK else 8
# 95% 双侧 t 临界值，按自由度取（QUICK 模式只有 3 对，不能用 20 对的 2.093）
try:
    from scipy import stats as _st
    def tcrit(df):
        return float(_st.t.ppf(0.975, max(1, int(df))))
except Exception:
    _TAB = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
            7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 14: 2.145,
            16: 2.120, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}

    def tcrit(df):
        df = max(1, int(df))
        return _TAB.get(df, 1.96 if df > 30 else 2.5)

with open(CKPT, "rb") as f:
    rec = pickle.load(f)

SHARE = np.array([r["share"] for r in rec], float)
RAW = np.array([r["raw"] for r in rec], float)
POS = np.array([r["pos"] for r in rec])
GAS = np.array([r["gas"] for r in rec])
DAY = np.array([r["day"] for r in rec])
CLS = sorted(set(GAS.tolist()))
Y = np.array([CLS.index(g) for g in GAS])
N = len(rec)

POSITIONS = ["L1", "L2", "L3", "L4", "L5"]
PAIRS = [(a, b) for a in POSITIONS for b in POSITIONS if a != b]
if QUICK:
    PAIRS = PAIRS[:3]

FEATS = {"SHARE": SHARE, "RAW": RAW, "BOTH": np.hstack([SHARE, RAW])}
FNAMES = ["SHARE", "RAW", "BOTH"]

print("=" * 104)
print("step33  k=10 的误差棒：抽样 8 次 + 配对比较")
print(f"样本 {N} 条；{len(PAIRS)} 对；每折抽 {N_TRIAL} 次")
print("=" * 104)


def new_rf():
    return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)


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


# ==================== 主循环：一次抽样，三特征共用 ====================
acc_by_pair = {p: {f: [] for f in FNAMES} for p in PAIRS}   # 每次抽样的准确率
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

    ytr = Y[tr]
    for f in range(n_fold):
        m_te = np.array([fold_of_day[DAY[i]] == f for i in pool])
        te, ad = pool[m_te], pool[~m_te]
        if len(te) < 10 or len(ad) < 20:
            continue
        yte, yad = Y[te], Y[ad]

        rng = np.random.default_rng(SEED * 100 + f)
        for _ in range(N_TRIAL):
            ch = sample_by_class(yad, 10, 10, rng)
            if len(ch) < 5:
                continue
            ya = np.concatenate([ytr, yad[ch]])
            for fname in FNAMES:
                F = FEATS[fname]
                Xa = np.vstack([F[tr], F[ad][ch]])
                clf = new_rf(); clf.fit(Xa, ya)
                acc_by_pair[(p, q)][fname].append(float((clf.predict(F[te]) == yte).mean()))

    print(f"  {p}->{q} 完成  （累计 {time.time() - t_start:.0f} 秒）")

# ==================== 汇总 ====================
valid = [k for k, a in acc_by_pair.items() if len(a["SHARE"]) > 0]
if not valid:
    print("没有有效结果。")
    sys.exit(0)


def arr(pair, f):
    return np.array(acc_by_pair[pair][f], float)


print("\n" + "=" * 104)
print(f"【主表】k=10 的 pooled 准确率 ± 单次抽样抖动（同折内 {N_TRIAL} 次抽样之间的标准差）")
print("=" * 104)
print(f"{'位置对':<10s}{'n次抽样':>8s}"
      f"{'SHARE':>18s}{'RAW':>18s}{'BOTH':>18s}")
print("-" * 104)

per_pair = {}
for (p, q) in valid:
    strs, row = [], {}
    for f in FNAMES:
        v = arr((p, q), f)
        row[f] = float(v.mean())
        strs.append(f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}")
    per_pair[(p, q)] = row
    print(f"{p}->{q:<7s}{len(arr((p, q), 'SHARE')):>8d}"
          f"{strs[0]:>18s}{strs[1]:>18s}{strs[2]:>18s}")

print("-" * 104)
means, ses = {}, {}
for f in FNAMES:
    v = np.array([per_pair[k][f] for k in per_pair])
    means[f] = float(v.mean())
    ses[f] = float(v.std(ddof=1) / np.sqrt(len(v)))
print(f"{'跨20对平均':<10s}{'':>8s}"
      f"{means['SHARE']:>18.3f}{means['RAW']:>18.3f}{means['BOTH']:>18.3f}")
print(f"{'标准误(SE)':<10s}{'':>8s}"
      f"{ses['SHARE']:>18.3f}{ses['RAW']:>18.3f}{ses['BOTH']:>18.3f}")

# 单次抽样抖动（全局）
jit = {f: float(np.mean([arr(k, f).std(ddof=1) for k in per_pair if len(arr(k, f)) > 1]))
       for f in FNAMES}
print(f"{'单次抽样抖动':<10s}{'':>8s}"
      f"{jit['SHARE']:>18.3f}{jit['RAW']:>18.3f}{jit['BOTH']:>18.3f}")

# ==================== 配对比较 ====================
print("\n" + "=" * 104)
print("【配对比较】同一对位置上，逐次相减（同一次抽样的 10 条样本完全相同）")
print("  差值 = 前者 − 后者；CI = 均值 ± t_crit(df) × 标准误")
print("=" * 104)
print(f"{'比较':<22s}{'平均差(点)':>12s}{'标准误':>9s}{'95% CI 下限':>13s}{'上限':>9s}{'t 值':>8s}{'结论':>10s}")
print("-" * 104)

pairs_to_test = [("BOTH", "SHARE"), ("SHARE", "RAW"), ("BOTH", "RAW")]
summary = {}
for a, b in pairs_to_test:
    d = np.array([per_pair[k][a] - per_pair[k][b] for k in per_pair])
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    tc = tcrit(len(d) - 1)
    lo, hi = m - tc * se, m + tc * se
    t = m / se if se > 1e-9 else float("nan")
    sig = "显著" if (lo > 0 or hi < 0) else "含0，不显著"
    summary[(a, b)] = (m, lo, hi, sig)
    print(f"{a + ' − ' + b:<22s}{m*100:>+12.2f}{se*100:>9.2f}{lo*100:>+13.2f}{hi*100:>+9.2f}{t:>8.2f}{sig:>10s}  (df={len(d)-1})")

# ==================== 结论 ====================
print("\n" + "=" * 104)
print("【怎么读】")
print("=" * 104)
print("  1) 『单次抽样抖动』这一行，就是'换一批 10 条样本，准确率会飘多少'。")
print("     若它明显大于配对差值的绝对值，说明 step30 里那 3~5 个点本来就是运气。")
print("  2) 配对比较的 CI 不跨 0，才可以说'差异真实存在'；跨 0 就必须写成'未检出差异'。")
print("  3) 注意：这里的'显著'是统计显著，不等于'效果值得追求'。")
print("     3 个点的差异即使显著，也要问：为了它多花 8 维特征，值不值？")

for (a, b), (m, lo, hi, sig) in summary.items():
    print(f"\n  {a} − {b}：{m*100:+.2f} 点，95% CI [{lo*100:+.2f}, {hi*100:+.2f}] → {sig}")
    if sig == "显著":
        print(f"     → 可以写：{a} 比 {b} 高 {m*100:.1f} 点（配对比较，20 对，p<0.05）")
    else:
        print(f"     → 只能写：{a} 与 {b} 的差异在本实验条件下未检出（CI 跨 0）")

print("\n  【写论文时的推荐表述】")
print("     不要写'某配置更好'，要写'某配置的配对差值为 X 点（95% CI [a, b]）'——")
print("     前者是主张，后者是事实。审稿人信后者。")
print("=" * 104)
