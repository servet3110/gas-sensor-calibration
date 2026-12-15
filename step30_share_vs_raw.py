# -*- coding: utf-8 -*-
"""
step30：归一化到底值多少？—— 同分类器、同分折、同 20 对，只换特征

【为什么必须先做这个（主卖点的直接证据）】
目前我们想说的一句话是：
    "跨位置部署时，先换特征（份额归一化），再补少量标签，最后才做分布对齐。"

但"换特征"这半句，我们**没有直接对照**：
    · 基线 RF 0.695 vs 基线 kNN 0.609  → 这是【分类器】差异，不是特征差异
    · 对方的 w/o DANN 11.33%          → 这是【别人的模型 + 别人的特征】，不能当证据
如果这个对照补不上，"归一化比对齐重要"就只是猜测，一被追问就塌。

【做什么】
同一批数据、同一批位置对（L1–L5 全 20 对）、同一分折方式、同一个分类器（RF），
只把输入特征换掉，看差多少：

    SHARE  份额      v / sum(v)                （我们现在用的）
    RAW    原始幅度   peak/R0 − 1                （未归一化，可正可负）
    ZSRC   源域标准化 (RAW − μ_src) / σ_src      （模拟对方"逐传感器 z-score"的做法，
                                                  但严格只用源域统计量，保证零适配）

每种特征跑两个条件：
    k=0    零适配
    k=10   每类约一条标签（均衡抽样）

【判据（先定，跑完不许改）】
  A. SHARE(k=0) 明显高于 RAW(k=0)          → 归一化本身有价值，且是免费的
  B. SHARE(k=10) 仍高于 RAW(k=10)          → 归一化与标签【互补】，不能相互替代
     SHARE(k=10) ≈ RAW(k=10)               → 10 条标签已经把归一化的价值吃掉了，
                                              主卖点要从"先换特征"改成"标签最省事"
  C. 若 RAW(k=0) 也不差（比如 >0.65）       → 我们高估了归一化的作用，需要降调

【口径】
600V / fan 060 / 10 类（CO 合并）/ L1–L5 / G1 同款提特征流程
目标域按日期 5 折，adapt 与 eval 不重叠；测试集剔除与源域同日样本
分类器统一 RandomForest(300)

【时间】首读数据约 3~5 分钟（需重新提取原始幅度，不能复用 step28 缓存），
        训练约 6~9 分钟。QUICK=True 约 1~2 分钟。
【跑完贴】主表（20 行）+ 汇总 + 结论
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
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", message=".*parallel.*delayed.*")

VOLT = "600V"
FAN = "060"
QUICK = False
SEED = 42
N_TRIAL_K = 2

GAS_FILES = s10.GASES_ALL[:3] if QUICK else s10.GASES_ALL
POSITIONS = ["L1", "L3", "L4", "L6"] if QUICK else ["L1", "L2", "L3", "L4", "L5"]
PAIRS = ([(a, b) for a in POSITIONS for b in POSITIONS if a != b][:2]
         if QUICK else [(a, b) for a in POSITIONS for b in POSITIONS if a != b])


def cls_of(zip_gas):
    return "CO" if zip_gas.startswith("CO_") else zip_gas


def list_files(zpath, pos):
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist()
                 if f"/{pos}/" in n and not n.endswith("/")]
    return sorted([n for n in names
                   if f"board_setPoint_{VOLT}" in n and f"_fan_setPoint_{FAN}_" in n])


def extract_share_raw(d):
    """与 step14 的 G1 完全同源：rel_amp = 每路峰值/R0 - 1；share = rel_amp 截负后归一化。
       这里额外把未归一化的 rel_amp 也返回，用于对照。"""
    t = d[:, 0] / 1000.0
    sp, rb, sens = d[:, 1:4], d[:, 4:7], d[:, 7:15]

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

    rel_amp = np.array([float(rn[:, j].max()) - 1.0 for j in range(8)])
    v = np.maximum(rel_amp, 0.0)
    s = v.sum()
    share = v / s if s > 1e-9 else np.zeros(8)
    return share, rel_amp


# ==================== 读数据（必须重提，缓存里只有份额） ====================
CKPT = os.path.join(HERE, "cache/cache_step30_%s.pkl" % ("quick" if QUICK else "full"))
rec = None
if os.path.exists(CKPT):
    try:
        with open(CKPT, "rb") as f:
            rec = pickle.load(f)
        if not {p for p in POSITIONS} <= {r["pos"] for r in rec}:
            rec = None
    except Exception:
        rec = None

if rec is None:
    print(f"读数据并提特征中（{VOLT} / fan {FAN}，3~5 分钟）...")
    t0 = time.time()
    rec = []
    for gf in GAS_FILES:
        zpath = os.path.join(s10.ROOT, gf + ".zip")
        if not os.path.exists(zpath):
            continue
        for pos in POSITIONS:
            for name in list_files(zpath, pos):
                try:
                    out = extract_share_raw(s10.read_data(zpath, name))
                except Exception:
                    continue
                if out is None:
                    continue
                share, raw = out
                rec.append(dict(gas=cls_of(gf), pos=pos,
                                day=os.path.basename(name)[:8],
                                share=share, raw=raw))
    print(f"读取耗时 {time.time() - t0:.1f} 秒，{len(rec)} 条")
    with open(CKPT, "wb") as f:
        pickle.dump(rec, f)
else:
    print(f"[缓存] 命中 {os.path.basename(CKPT)}，{len(rec)} 条样本")

SHARE = np.array([r["share"] for r in rec], float)
RAW = np.array([r["raw"] for r in rec], float)
POS = np.array([r["pos"] for r in rec])
GAS = np.array([r["gas"] for r in rec])
DAY = np.array([r["day"] for r in rec])
CLS = sorted(set(GAS.tolist()))
Y = np.array([CLS.index(g) for g in GAS])
N = len(rec)

print("=" * 104)
print("step30  归一化值多少：只换特征，其他全部相同")
print(f"口径：{VOLT} / fan {FAN} / {len(CLS)} 类 / RF(300) / 试验级")
print(f"样本 {N} 条；原始幅度分布：均值 {RAW.mean():.3f}，中位数 {np.median(RAW):.3f}，"
      f"负值占比 {float((RAW < 0).mean()):.1%}")
print("=" * 104)


# ==================== 工具 ====================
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


ROWS = ["SHARE k0", "SHARE k10", "RAW k0", "RAW k10", "BOTH k0", "BOTH k10"]

print("\n" + "=" * 104)
print("【主表】pooled 准确率")
print("  SHARE=份额(我们)  RAW=原始幅度(未归一化)  BOTH=两者拼接(16维)")
print("=" * 104)
print(f"{'位置对':<10s}" + "".join(f"{r:>11s}" for r in ROWS))
print("-" * 104)

res = {r: {} for r in ROWS}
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

    FEATS = {
        "SHARE": SHARE,
        "RAW": RAW,
        "BOTH": np.hstack([SHARE, RAW]),
    }

    correct = {r: 0.0 for r in ROWS}
    total = 0

    for f in range(n_fold):
        m_te = np.array([fold_of_day[DAY[i]] == f for i in pool])
        te, ad = pool[m_te], pool[~m_te]
        if len(te) < 10 or len(ad) < 20:
            continue
        yte = Y[te]
        total += len(te)

        for fname, F in FEATS.items():
            Xs, Xte, Xad = F[tr], F[te], F[ad]

            clf = new_rf(); clf.fit(Xs, Y[tr])
            correct[f"{fname} k0"] += int((clf.predict(Xte) == yte).sum())

            rng = np.random.default_rng(SEED + f)
            accs = []
            for _ in range(N_TRIAL_K):
                ch = sample_by_class(Y[ad], 10, 10, rng)
                if len(ch) < 5:
                    continue
                Xa = np.vstack([Xs, Xad[ch]])
                ya = np.concatenate([Y[tr], Y[ad][ch]])
                c2 = new_rf(); c2.fit(Xa, ya)
                accs.append((c2.predict(Xte) == yte).mean())
            if accs:
                correct[f"{fname} k10"] += float(np.mean(accs)) * len(te)

    if total == 0:
        continue
    print(f"{p}->{q:<7s}" + "".join(f"{correct[r] / total:>11.3f}" for r in ROWS))
    for r in ROWS:
        res[r][(p, q)] = correct[r] / total

print("-" * 104)
print(f"（耗时 {time.time() - t_start:.0f} 秒）")

if not res["SHARE k0"]:
    print("没有有效位置对，检查数据。")
    sys.exit(0)

# ==================== 汇总 ====================
print("\n" + "=" * 104)
print("【汇总】")
print("=" * 104)
means = {r: float(np.mean(list(res[r].values()))) for r in ROWS}
for r in ROWS:
    print(f"  {r:<12s}{means[r]:>8.3f}")

# 按是否涉及 L1 分组
l1_keys = [k for k in res["SHARE k0"] if "L1" in k]
other_keys = [k for k in res["SHARE k0"] if "L1" not in k]
print("\n  按是否涉及 L1 分组：")
for name, keys in [("涉及 L1", l1_keys), ("不涉及 L1", other_keys)]:
    if not keys:
        continue
    line = f"    {name:<10s}{len(keys):>3d} 对   "
    for r in ROWS:
        line += f"{r}={np.mean([res[r][k] for k in keys]):.3f}  "
    print(line)

# ==================== 判据 ====================
print("\n" + "=" * 104)
print("【结论】")
print("=" * 104)
s0, s10 = means["SHARE k0"], means["SHARE k10"]
r0, r10 = means["RAW k0"], means["RAW k10"]
b0, b10 = means["BOTH k0"], means["BOTH k10"]

print(f"  ① 归一化的价值（零适配）：SHARE {s0:.3f}  −  RAW {r0:.3f}  =  {s0 - r0:+.3f}")
if s0 - r0 > 0.05:
    print("     -> 成立：份额归一化本身带来显著提升，且不花任何代价。")
elif s0 - r0 > 0.01:
    print("     -> 有提升但不显著，措辞要收敛为『略有帮助』。")
else:
    print("     -> 不成立：归一化没有带来提升，主卖点要撤。")

print(f"\n  ② 份额与原始幅度是否互补（拼接成 16 维）：BOTH {b0:.3f}  −  max(SHARE,RAW) {max(s0, r0):.3f}  =  {b0 - max(s0, r0):+.3f}")
if b0 - max(s0, r0) > 0.02:
    print("     -> 互补：两套信息都在用，份额没有把原始幅度的信息全丢掉。")
else:
    print("     -> 不互补：原始幅度里没有份额之外的额外信息，归一化确实只丢了『整体增益』。")
print("     注：随机森林对逐特征 z-score 完全免疫（阈值跟着平移，划分不变），")
print("         所以对方用 z-score 是为了喂神经网络；对树模型它等于没做。")

print(f"\n  ③ 加了 10 条标签后，归一化还值不值：")
print(f"     SHARE k10 {s10:.3f}  −  RAW k10 {r10:.3f}  =  {s10 - r10:+.3f}")
if s10 - r10 > 0.03:
    print("     -> 仍然互补：归一化和标签各有各的贡献，两者都要。")
elif s10 - r10 > -0.01:
    print("     -> 差距被标签吃掉了：10 条标签可以替代归一化的作用。")
    print("        主卖点要改成『最少成本的是标 10 条』，不能再强调『先换特征』。")
else:
    print("     -> RAW+k10 反而更高，说明我们的特征在某些对上有信息损失，需检查。")

print(f"\n  ④ 标签的增量：")
print(f"     SHARE: {s0:.3f} → {s10:.3f}  ({s10 - s0:+.3f})")
print(f"     RAW  : {r0:.3f} → {r10:.3f}  ({r10 - r0:+.3f})")
print("     难度越低的位置对，标签增量应越小；若 RAW 的增量远大于 SHARE，")
print("     说明标签主要在『替归一化擦屁股』，而不是提供新信息。")

print("\n  【一句话结论怎么写，取决于上面 ① ③ 两个数】")
print("-" * 104)
print("=" * 104)
