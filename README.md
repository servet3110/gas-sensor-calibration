# 跨位置变化下的电子鼻校准：特征、分布与标签三类手段的对照研究

《深度学习》课程结课作业配套代码。

电子鼻更换采样位置后，气流条件改变会使传感器响应分布偏移，分类准确率明显下降。
本仓库在同一数据、同一分折、同一测试集下，比较三类补偿手段的收益与代价：

| 层次 | 代表方法 | 需要目标域什么 | 20 对平均准确率 |
|---|---|---|---|
| 特征层 | 逐样本份额归一化 | 无需目标域数据 | 0.693（零标签） |
| 分布层 | 均值平移 / CORAL / 子空间对齐 / 自训练 | 目标域无标签数据 | 0.581 至 0.584（5 对口径） |
| 标签层 | 每类 1 条共 10 条标签 | 10 条标注 | 0.831（随机森林）/ 0.850（MLP） |

另加多层感知机（MLP）作为深度基线，结论不变：两种分类器下 10 条标签的收益量级一致，
配对差均未超过 95% 置信区间（差异未检出）。

## 目录结构

```
.
├── step10_fusion_ablation.py          公共模块：读取数据 zip、构造特征、评估
├── step14_norm_transient_vs_steady.py  特征提取（瞬态/归一化），step29 依赖
├── step29_all_pairs_ladder.py          20 个位置对的阶梯对照（零标签 / 四种对齐 / 10 条标签）
├── step30_share_vs_raw.py              份额 vs 原始幅度 vs 拼接特征对照，并生成样本缓存
├── step33_ci_paired_k10.py             k=10 的抽样波动与配对置信区间
├── step38_mlp_vs_rf.py                 深度基线：MLP 与随机森林
├── cache/
│   ├── cache_step28_full.pkl           step29 的样本缓存
│   └── cache_step30_full.pkl           step30 的样本缓存（995 条）
└── results/
    └── step38_result.txt               step38 的完整输出
```

## 环境

Python 3.10 及以上，依赖 numpy 与 scikit-learn：

```bash
pip install -r requirements.txt
```

本机运行环境：Python 3.14、scikit-learn 1.9.1、numpy，CPU 单线程。

## 数据

UCI Machine Learning Repository — *Gas sensor arrays in open sampling settings*（Vergara, 2013）：

<https://archive.ics.uci.edu/dataset/251/gas+sensor+arrays+in+open+sampling+settings>

下载后把 11 个 `.zip` 文件（`Acetaldehyde_500.zip`、`Acetone_2500.zip`、…）放到本目录的 `data/` 下；
也可以用环境变量指定目录：`set GAS_DATA_DIR=D:\你的数据目录`（Windows）或
`export GAS_DATA_DIR=/你的数据目录`（Linux/macOS）。

数据文件体积较大，未随仓库提交。

## 运行

按下面顺序运行（前一步的缓存供后一步使用）：

```bash
python step30_share_vs_raw.py        # 生成 cache/cache_step30_full.pkl
python step33_ci_paired_k10.py       # 配对置信区间（复用上面的缓存）
python step38_mlp_vs_rf.py           # MLP 对照（复用上面的缓存）
python step29_all_pairs_ladder.py    # 阶梯对照
```

说明：

- `step33_ci_paired_k10.py` 与 `step38_mlp_vs_rf.py` 会优先读取 `cache/cache_step30_full.pkl`，
  若缓存存在则无需原始数据；删除缓存后才会重新读数据。
- `step38_mlp_vs_rf.py` 支持快速模式：`set QUICK=1`（Windows）或 `QUICK=1 python step38_mlp_vs_rf.py`
  （Linux/macOS），只用 2 个位置对先跑通。
- 完整运行耗时较长（十几分钟到数十分钟，视机器而定）；本次 step38 完整版实测约 6 分钟。
- 若只想验证流程能否跑通，可先跑 `QUICK=1 python step38_mlp_vs_rf.py`（约 30 秒）。

## 主要口径

- 数据集：开放采样气体传感器阵列（Vergara 2013），9 个模块中选用 Board 5 的 8 路传感器
- 加热电压 600 V，风速 3900 rpm，10 类（CO 两个浓度合并），位置 L1 至 L5
- 20 个有向位置对（源位置→目标位置）
- 目标域按采集日期切 5 折，并剔除与源域同日的样本
- 评价指标：pooled 准确率（总正确数 ÷ 总样本数）
- 分类器：随机森林（300 棵树，random_state=42）；MLP（8→64→10，ReLU，Adam）

## 参考文献

1. Yang Q, Liu J, Shi Y, et al. MDFE-Net: A meta-learning driven dual-branch feature extraction
   network for E-nose sensor drift adaptation. *ACS Sensors*, 2026, 11(5): 4057–4067.
2. UCI Machine Learning Repository. Gas sensor arrays in open sampling settings, 2013.
3. Huang X, Sun B, Gan W, et al. Drift compensation for gas detection in open environments using
   electronic nose via deep unsupervised adversarial domain adaptation.
   *Sensors and Actuators B: Chemical*, 2026, 454: 139594.
4. Sun B, Saenko K. Deep CORAL: Correlation alignment for deep domain adaptation. ECCV Workshops, 2016.
5. Breiman L. Random forests. *Machine Learning*, 2001, 45(1): 5–32.
