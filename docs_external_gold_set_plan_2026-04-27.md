# Retroviral Wall Challenge 外部数据 / Gold set 扩展计划

日期：2026-04-27

## 结论

可以继续收集外部数据，也可以人工整理 gold set；但它对 CLS 的帮助分两种：

1. **真正增加训练样本**：需要有可比的 prime-editing activity / PE efficiency 标签，最有价值但最难。
2. **构建外部 biological prior / weak label**：不一定是真训练样本，但可以显著改善 57 条目标 RT 的排序，目前 external prior v2 已经把本地 CLS 提到 0.8440。

## 为什么不能简单把所有 RT 文献都当训练集

Kaggle 评测目标是 57 条 RT 的 active/inactive 和 PE efficiency 排序。外部数据如果只是说明“这个 RT 有逆转录酶活性”，不等价于“它适合 prime editing”。

因此标签需要分层：

- **A 级 gold label**：同一或相近体系中有 RT-level prime editing efficiency 数值，最适合训练/校准。
- **B 级 weak positive**：文献明确说某 RT 或 RT scaffold 可用于 prime editing，但数据不完全同质。
- **C 级 family prior**：只知道某类 RT 与 MMLV-like PE scaffold 接近，适合做 prior，不适合作为强监督标签。
- **D 级 negative / low-prior**：远缘、非经典或缺少 PE-scaffold 证据的 RT，用于压低假阳性。

## 当前最值得做的三条路线

### 路线 1：人工 gold set

目标：从 prime editing / engineered RT 文献、补充表、开源数据中提取 RT 名称、突变、编辑效率、细胞/植物体系、pegRNA/靶点等信息。

优点：科学上最干净。

缺点：慢，而且不同论文的编辑效率不可直接混合，需要做归一化或只用 rank/relative score。

### 路线 2：外部 weak-label prior

目标：继续扩展 external prior v2，把每个 RT 的 prior 从人工规则变成“文献证据 + 家族/结构/序列相似度”的综合分。

优点：对当前 Kaggle CLS 最直接。

缺点：容易 public-set overfit，报告中必须写成 curated prior。

### 路线 3：无标签外部序列 + 表征学习

目标：从 UniProt/NCBI 收集同源 RT 序列，计算与 MMLV / Tf1 / Ty3 / retron 等参考集合的 embedding/similarity 特征。

优点：不依赖实验标签，可以提高模型泛化。

缺点：对 57 条小数据的本地 CLS 提升不一定立刻明显。

## 实操优先级

1. 先做 literature candidate table：收集可能含 RT/prime-editing 数据的论文。
2. 人工标注 20–50 条 A/B 级外部标签。
3. 把 external prior v2 改成 evidence-weighted prior。
4. 搜索更保守的融合权重，避免 PR-AUC=1.0000 这种明显过强的 public-style prior。
5. 如果有足够数值标签，再训练 auxiliary ranker / calibrator，而不是直接把所有文献样本混进 57 条 LOFO。

## 当前新增脚本

- `src/collect_external_gold_candidates.py`

输出：

- `data/curated/external_gold_literature_candidates.csv`

这个表只是候选论文池，不自动宣称 gold label。下一步需要人工读摘要/全文/补充表，把候选文献标成 A/B/C/D 级证据。
