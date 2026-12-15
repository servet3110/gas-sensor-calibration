# -*- coding: utf-8 -*-
"""
step38：深度基线对照 —— MLP 与随机森林，同一分折、同一批 10 条样本

【为什么加这一步】
此前所有结果都建立在经典机器学习上（随机森林、kNN、浅层 CORAL）。
课程作业要求技术选择里要有"深度学习"成分，同时也要回答一个真问题：
换成神经网络，10 条标签的收益会不会更大？

【MLP 是什么】
多层感知机：输入 8 维 → 隐藏层 64 个神经元（ReLU）→ 输出 10 类，
层间全连接、用反向传播调权重。它是深度学习里最小的网络，sklearn 自带。

【公平性怎么保证（关键）】
  1) 同一批数据、同一分折：目标域按采集日期切 5 折，并剔除与源域同日的样本
  2) 同一次抽样的 10 条样本：两个分类器喂的是**同一批索引**，因此可逐对相减
  3) 输入统一做源域标准化（用源域均值/标准差），因为 MLP 对量纲敏感；
     随机森林不需要但有它也不受影响 —— 这样比较就是"只换分类器"
  4) 超参不针对 MLP 调优（隐藏层固定 64、adam、默认 alpha），避免人为偏袒

【口径】600V / fan 060 / 10 类 / L1–L5 / 20 个有向对 / 目标域按日期 5 折
        复用 step30 缓存 .cache_step30_full.pkl，不重读原始数据

【时间】20 对 × 5 折 × (k=0:1 次 + k=10:3 次) × 2 分类器。MLP 约 2~5 分钟。
【怎么跑】把 QUICK 改成 True 先跑通 2 对；False 跑完整版。跑完把输出贴回来。
"""
import os
import sys
import time
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "cache/cache_step30_full.pkl")
if not os.path.exists(CKPT):
    print("缺少 step30 缓存，请先跑 step30（QUICK=False）。")
    sys.exit(0)

warnings.filterwarnings("ignore")

QUICK = os.environ.get("QUICK", "0") == "1"   # 想先跑通：命令行 QUICK=1 python step38_mlp_vs_rf.py
SEED = 42
N_TRIAL = 2 if QUICK else 3          # k=10 条件下每折重复抽几次
K = 10
HIDDEN = (64,)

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
FEAT = SHARE                          # 主口径：份额特征

POSITIONS = ["L1", "L2", "L3", "L4", "L5"]
PAIRS = [(a, b) for a in POSITIONS for b in POSITIONS if a != b]
if QUICK:
    PAIRS = PAIRS[:2]

print("=" * 96)
print("step38  MLP vs 随机森林（同一分折、同一批 10 条抽样）")
print(f"样本 {N} 条 | {len(PAIRS)} 个位置对 | 特征 8 维份额 | 每折抽 {N_TRIAL} 次")
print("=" * 96)


def new_clf(name):
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1)
    return MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu",
                         solver="adam", alpha=1e-4, batch_size=32,
                         max_iter=500, random_state=SEED)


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


# k=0 与 k=10 两种条件，各自按对记录每次的准确率
acc = {cond: {p: {"RF": [], "MLP": []} for p in PAIRS} for cond in ("k0", "k10")}
t0 = time.time()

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

    for f in range(n_fold):
        m_te = np.array([fold_of_day[DAY[i]] == f for i in pool])
        te, ad = pool[m_te], pool[~m_te]
        if len(te) < 10 or len(ad) < 20:
            continue

        # 标准化：只用源域拟合，避免把测试折信息带进来
        scaler = StandardScaler().fit(FEAT[tr])
        Xtr = scaler.transform(FEAT[tr])
        Xte = scaler.transform(FEAT[te])
        Xad = scaler.transform(FEAT[ad])
        ytr, yte, yad = Y[tr], Y[te], Y[ad]

        # ---------- 条件一：零标签 ----------
        for name in ("RF", "MLP"):
            clf = new_clf(name)
            clf.fit(Xtr, ytr)
            acc["k0"][(p, q)][name].append(float((clf.predict(Xte) == yte).mean()))

        # ---------- 条件二：每类 1 条共 10 条 ----------
        rng = np.random.default_rng(SEED * 100 + f)
        for _ in range(N_TRIAL):
            ch = sample_by_class(yad, K, len(CLS), rng)
            if len(ch) < 5:
                continue
            Xa = np.vstack([Xtr, Xad[ch]])
            ya = np.concatenate([ytr, yad[ch]])
            for name in ("RF", "MLP"):
                clf = new_clf(name)
                clf.fit(Xa, ya)
                acc["k10"][(p, q)][name].append(float((clf.predict(Xte) == yte).mean()))

    print(f"  {p}->{q} 完成（累计 {time.time() - t0:.0f} 秒）")

# ==================== 汇总 ====================
valid = [p for p in PAIRS if len(acc["k0"][p]["RF"]) > 0]
if not valid:
    print("没有有效结果。")
    sys.exit(0)


def pair_mean(cond, name, p):
    v = acc[cond][p][name]
    return float(np.mean(v)) if v else float("nan")


print("\n" + "=" * 96)
print("【逐对结果】准确率（条件：零标签 / 每类 1 条）")
print("=" * 96)
hdr = f"{'位置对':<10s}{'RF k0':>9s}{'MLP k0':>9s}{'RF k10':>10s}{'MLP k10':>10s}"
print(hdr)
print("-" * 96)
for p in valid:
    print(f"{p[0]}->{p[1]:<7s}"
          f"{pair_mean('k0', 'RF', p):>9.3f}{pair_mean('k0', 'MLP', p):>9.3f}"
          f"{pair_mean('k10', 'RF', p):>10.3f}{pair_mean('k10', 'MLP', p):>10.3f}")

print("-" * 96)
for name in ("RF", "MLP"):
    m0 = np.mean([pair_mean("k0", name, p) for p in valid])
    m10 = np.mean([pair_mean("k10", name, p) for p in valid])
    print(f"  {name:<4s} 跨 {len(valid)} 对平均：零标签 {m0:.3f} → 10 条标签 {m10:.3f}（增益 {100*(m10-m0):+.1f} 点）")

# ==================== 配对比较 ====================
try:
    from scipy import stats as _st

    def tcrit(df):
        return float(_st.t.ppf(0.975, max(1, int(df))))
except Exception:
    _TAB = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
            8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 14: 2.145, 16: 2.120,
            18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}

    def tcrit(df):
        df = max(1, int(df))
        return _TAB.get(df, 1.96 if df > 30 else 2.5)


print("\n" + "=" * 96)
print("【配对比较】同一对位置上逐差相减（同一次抽样，仅换分类器）")
print("=" * 96)
for cond, label in (("k0", "零标签"), ("k10", "10 条标签")):
    d = np.array([pair_mean(cond, "MLP", p) - pair_mean(cond, "RF", p) for p in valid])
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    tc = tcrit(len(d) - 1)
    lo, hi = m - tc * se, m + tc * se
    t = m / se if se and se > 1e-9 else float("nan")
    sig = "显著" if (lo > 0 or hi < 0) else "含 0，不显著"
    print(f"  MLP - RF（{label}）：{m*100:+.2f} 点，95% CI [{lo*100:+.2f}, {hi*100:+.2f}]，"
          f"t={t:.2f}，df={len(d)-1} → {sig}")

print("\n" + "=" * 96)
print("【怎么读】")
print("  1) 若 MLP 在 k=10 下不高于 RF，结论是：10 条标签的收益来自'给每类锚定边界'，")
print("     而不是模型容量 —— 神经网络在这个样本量下并不占便宜。")
print("  2) 若 MLP 明显更高，则原结论要加一句'加深度模型还能再涨 X 点'，但不改变成本排序。")
print("  3) 报告时把两行都带上，不要只挑好看的一行。")
print("=" * 96)
