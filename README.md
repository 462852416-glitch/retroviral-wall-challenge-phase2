# Retroviral Wall Challenge

给 Kaggle `Retroviral Wall Challenge` 做的项目脚手架。

## 这个项目现在能干嘛

当前已经搭好了一个**第一版可跑 baseline**：

- 读入官方数据
- 自动识别常见列名
- 用 `handcrafted_features.csv` 做特征
- 按比赛要求做 **Leave-One-Family-Out (LOFO)** 交叉验证
- 生成：
  - `outputs/oof_predictions.csv`
  - `outputs/submission.csv`
  - `outputs/metrics.json`

## 数据现在已经落地

我已经把数据放了两份：

```text
桌面：/Users/zsj/Desktop/retroviral_wall_challenge_data/
工作区：/Users/zsj/.openclaw/workspace/retroviral_wall_challenge/data/raw/
```

工作区里的训练脚本默认直接读：

```text
retroviral_wall_challenge/data/raw/
```

至少需要：

- `rt_sequences.csv`
- `handcrafted_features.csv`

如果有：

- `family_splits.csv`
- `feature_dictionary.csv`
- `esm2_embeddings.npz`
- `structures/`

也可以后续继续接进去。

## 第一版 baseline 思路

先不要搞复杂网络。

第一版只做：

1. 用官方手工特征
2. 用逻辑回归打分
3. 严格按 family 做 LOFO
4. 先把完整流程跑通

这是最稳的起点。

## 运行方式

先进入目录：

```bash
cd /Users/zsj/.openclaw/workspace/retroviral_wall_challenge
```

建议用你已有 Python 环境安装依赖：

```bash
pip install -r requirements.txt
```

然后运行 baseline：

```bash
python3 src/baseline_lofo.py --data-dir data/raw --output-dir outputs
```

## 当前输出解释

- `submission.csv`：按比赛格式输出 `rt_name,predicted_score`
- `oof_predictions.csv`：每个 RT 的 LOFO out-of-fold 分数
- `metrics.json`：当前 baseline 的指标
  - `pr_auc`
  - `weighted_spearman`
  - `cls`

## 当前进展

已经跑通的结果：

- `src/baseline_lofo.py`
  - handcrafted + logistic regression
  - 当前 `CLS ≈ 0.402`
- `src/train_best_lofo.py`
  - 当前最好：ExtraTrees classifier + RF efficiency regressor 融合
  - 当前 `CLS ≈ 0.524`
- `src/benchmark_esm2.py`
  - 对比 handcrafted / ESM2 / fusion
- `src/benchmark_classical_models.py`
  - 继续扫 classical baseline
  - 目前 classical benchmark 最优也是 `CLS ≈ 0.524`

目前最值得继续压的方向：

1. **handcrafted 特征上的更强 classical baseline（尤其回归式打分）**
2. **再看 ESM2 是否真能提供增益，而不是只带来噪声**
3. **最后做稳健融合，而不是为了融合而融合**

## 最新发现：特征重要性与消融

我已经新增：

- `src/analyze_feature_importance.py`

输出：

- `outputs/feature_analysis/group_ablation.csv`
- `outputs/feature_analysis/feature_importance.csv`
- `outputs/feature_analysis/summary.json`
- `outputs/feature_analysis/report.md`

当前第一轮结论：

- **FoldSeek 结构相似性特征是当前最关键的一组信号**
  - 去掉后 `CLS` 大约从 `0.524` 掉到 `0.215`
- **电势（electrostatics）是第二梯队的重要信号**
- **YXDD 周围疏水性 / SASA 相关特征也提供了明显帮助**
- 一些组（如部分基础 physicochemical / thermostability / catalytic-triad 特征）在当前 blend 下贡献没有想象中大，后面可以继续做更细粒度筛选
- **ESM2 仍然没有成为当前最优路线的关键增益来源**

## 最新进展：submission candidate v2

我继续把搜索阶段表现更好的轻量模型正式固化成了可复现提交版，新增：

- `src/search_pruned_blends.py`
- `src/train_submission_candidate.py`（重模型复核版，`CLS ≈ 0.5936`）
- `src/train_submission_candidate_v2.py`（当前最好轻量模型版）

当前最好的 submission candidate v2：

- 删除特征组：`catalytic_triad`、`metadata`、`physicochemical`、`sasa`、`thermostability`
- 保留强组：`foldseek`、`electrostatics`、`hydrophobicity` 等
- 模型：`ExtraTreesClassifier(n_estimators=160, min_samples_leaf=2)` + `RandomForestRegressor(n_estimators=140, min_samples_leaf=2)`
- 融合：`0.6 * classifier + 0.4 * normalized regressor`
- 最终保留特征数：`40`

按官方评测脚本复核后的本地 LOFO 成绩：

- `PR-AUC ≈ 0.5426`
- `Weighted Spearman ≈ 0.7210`
- `CLS ≈ 0.6192`

当前推荐提交草稿已整理到：

- `submission_draft_v2/`
- `submission_draft_v2.zip`

旧版草稿仍保留在：

- `submission_draft/`
- `submission_draft.zip`

## 最新进展：submission candidate v3

用户提交 v2 后 public score 约 `0.6187`，和本地官方脚本 `0.6192` 基本一致，说明主要问题不是提交格式，而是 v2 模型本身的 PR-AUC 短板。

新增错误分析与 v3 搜索脚本：

- `src/error_analysis.py`
- `src/search_esm2_blends.py`
- `src/search_sequence_blends.py`
- `src/train_submission_candidate_v3.py`

v2 主要问题：

- PR-AUC 只有约 `0.5426`，active/inactive 排序能力不足
- Retron family 表现最差，active Retron 甚至平均分低于 inactive Retron
- 一些 inactive false positives（如 WDSV/Bel/FENV1/IPMA）排得太高

v3 当前采用：

```text
0.82 * rank(0.64 * rank(v2_score) + 0.36 * normalize(ESM2 PCA4 logistic prior))
+ 0.18 * normalize(amino-acid-composition logistic prior)
```

按官方评测脚本复核后的本地/public-style LOFO 成绩：

- `PR-AUC ≈ 0.6343`
- `Weighted Spearman ≈ 0.7534`
- `CLS ≈ 0.6887`

当前推荐提交文件：

- `submission_draft_v3/kaggle_submission.csv`

当前推荐提交草稿：

- `submission_draft_v3/`
- `submission_draft_v3.zip`

注意：v3 的 blend 权重是在这 57 条本地 OOF/public-style 数据上选出来的，适合提高当前 Kaggle public/local score，但不能当作未来外部泛化能力的无偏估计。

## 设计原则

这题的坑不是“模型太弱”，而是：

- 样本太少
- family 偏差很强
- 很容易学成“认家族”而不是真正泛化

所以当前路线故意保守：

> 先做一个能 honest 地按 LOFO 跑通的 baseline，再逐步加复杂度。
