# 河南省冬小麦产量预测项目

本项目面向“创新统计赋能粮食安全：基于多模态时空融合图网络的冬小麦产量预测”比赛题，使用 `raw_data` 中的遥感 NDVI、日尺度气象、土壤高程静态属性和 2000-2024 年地市小麦单产数据，构建河南 18 个地市的冬小麦产量预测管线。

## 方法概览

- 作物年度：预测年份 `Y` 使用上一年 10 月到当年 6 月的冬小麦生育季数据。
- 时序粒度：将 NDVI 和气象数据聚合为 9 个逐月时期，顺序为 10, 11, 12, 1, 2, 3, 4, 5, 6 月。
- 多模态输入：NDVI 月统计特征、气象月统计特征、土壤和高程静态特征。
- 空间图：基于地市经纬度构建 K 近邻距离图，边权采用 RBF 距离衰减。
- 模型：NDVI TCN 编码器 + 气象 TCN 编码器 + 静态 MLP 编码器，经特征融合后进入两层图卷积网络，输出每个地市的单产。

## 目录

```text
raw_data/                 原始数据
src/preprocess.py         数据清洗、聚合、补缺、图构建
src/model.py              多模态时空融合图网络
src/train.py              训练、评估、保存模型
src/predict.py            模型推理
data/processed/           预处理输出
outputs/                  训练结果、指标、图表、模型权重
```

## 运行

```powershell
python -m src.preprocess --raw-dir raw_data --out-dir data/processed --k-neighbors 4
python -m src.train --data-path data/processed/dataset.npz --output-dir outputs --epochs 800
python -m src.visualize_graph --processed-dir data/processed --out-dir outputs/figures --year 2024
```

默认划分为：2000-2020 训练，2021-2022 验证，2023-2024 测试。可以通过 `--train-end-year` 和 `--val-end-year` 调整。

Windows 环境下如果 Intel OpenMP 被多个数值库重复加载，训练脚本会自动设置兼容环境变量 `KMP_DUPLICATE_LIB_OK=TRUE`，用于保证本地 CPU 训练可以完成。

## 时空图可视化

绘制空间图和时空层叠图：

```powershell
python -m src.visualize_graph --processed-dir data/processed --out-dir outputs/figures --year 2024
```

绘制多年平均整体情况：

```powershell
python -m src.visualize_graph --processed-dir data/processed --out-dir outputs/figures --year all --label cn
```

输出文件：

- `outputs/figures/spatial_graph_2024.png`：18 个地市的 K 近邻空间图，节点颜色表示 2024 年小麦单产。
- `outputs/figures/spatiotemporal_graph_2024.png`：10 月到次年 6 月的 9 层时空图，层内为空间边，层间为同一地市的时间边，节点颜色表示 NDVI 均值。
- `outputs/figures/spatial_graph_all_years.png`：节点颜色表示 2000-2024 年多年平均小麦单产。
- `outputs/figures/spatiotemporal_graph_all_years.png`：节点颜色表示 2000-2024 年多年平均 NDVI。
- `outputs/figures/adjacency_heatmap.png`：地市空间邻接权重矩阵热力图。

如果想用中文标签：

```powershell
python -m src.visualize_graph --label cn
```

## 对比实验与消融实验

默认只运行论文主对比表中的 5 个模型，避免实验表过长：

```powershell
python -m src.experiments --data-path data/processed/dataset.npz --output-dir outputs/experiments --epochs 20000
```

主对比模型围绕“纯气象时序模型”和“时序编码器+GCN 融合土壤/高程静态信息”展开：

- 纯气象输入：`RF(气象)`、`GRU(气象)`、`TCN(气象)`。
- 传统机器学习静态融合：`RF(气象+土壤高程)`、`SVR(气象+土壤高程)`。

默认静态输入使用 `static_region.csv` 中的土壤、高程、灌溉等农学静态变量，并排除 `lat`、`lon`。若确实需要包含经纬度，可以加参数 `--static-feature-set all`。

论文主表会输出到：

- `outputs/experiments/paper_model_comparison.csv`
- `outputs/experiments/paper_model_comparison.md`
- `outputs/experiments/paper_model_comparison.png`

表格列为 `模型`、`MSE`、`RMSE/(kg·hm^-2)`、`MAPE/%`，对应测试集结果。

如果需要单独运行消融实验：

```powershell
python -m src.experiments --suite ablation --data-path data/processed/dataset.npz --output-dir outputs/experiments_ablation --epochs 2000
```

消融实验围绕主模型 `TCN+GCN(气象+土壤高程)` 展开：

- `tcn_gcn_meteo_static`：完整模型，TCN 编码气象时序，GCN 融合土壤高程静态节点信息。
- `tcn_meteo`：去掉 GCN 和静态节点信息，仅保留 TCN 气象时序分支。
- `gcn_static`：去掉 TCN 和气象时序分支，仅保留 GCN 土壤高程静态分支。
- `tcn_mlp_meteo_static`：不用 GCN，改为 MLP 直接融合土壤高程，用于判断图结构是否比直接拼接更有效。

完整实验结果会输出到 `outputs/experiments/`：

- `experiment_results.csv`：所有实验的训练、验证、测试指标。
- `test_ranking.csv`：按测试集 RMSE 排序的模型排名。
- `ablation_summary.csv`：相对完整 `TCN+GCN(气象+土壤高程)` 模型的消融变化。
- `figures/experiment_test_rmse_ranking.png`：测试集 RMSE 排名图。

## 输出

- `data/processed/yield_panel.csv`：地市-年份产量面板。
- `data/processed/temporal_panel.csv`：地市-年份-月份多模态时序特征。
- `data/processed/region_meta.csv`：地市静态特征。
- `data/processed/graph_edges.csv`：空间图边表。
- `data/processed/dataset.npz`：训练用张量。
- `outputs/metrics.json`：训练、验证、测试指标，并包含上一年同地市产量基线。
- `outputs/predictions.csv`：逐地市逐年份预测结果。
- `outputs/checkpoints/best_model.pt`：验证集最优模型。
- `outputs/figures/`：损失曲线和预测散点图。

## 说明

原始 NDVI 数据缺少济源市。本项目保留济源为图中的完整节点，并按“同一年同月省内均值、同月全局均值”的顺序进行遥感特征补齐，同时保留 `ndvi_was_missing` 标记，让模型知道该节点遥感信息来自补缺。

由于只有 12 个作物年度，本项目在 `metrics.json` 中额外输出“上一年同地市产量”基线，便于比赛论文中说明深度模型相对强统计基线的收益与局限。
