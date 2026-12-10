# 特征选择审计

> 生成时间：2026-12-04T00:43:23+00:00  
> 目的：检验“重新做特征选择”是否比当前冻结的 10 项面板更稳、更准。

## 方法

- 候选：41 个实验室指标（不含年龄、性别、编号）。
- 稳定性选择：标准化 + LassoCV 选 alpha，再做 300 次 bootstrap Lasso，统计入选频率。
- 嵌套验证：外层 5×5 repeated CV；每个训练折内部重新做稳定性选择，再拟合 GP；外层测试不参与选择。
- 入选阈值：频率 ≥ 0.70；面板限制 6–12 个。

## 全量数据稳定性（前 20）

| 特征 | 入选频率 |
|---|---:|
| CD8+ Central Memory T Cells | 0.997 |
| Classical Monocytes | 0.840 |
| CD4+CD278+ | 0.813 |
| CD4+ Activated Effector Memory T Cells | 0.813 |
| CX3CR1-CD27+ | 0.770 |
| CD8+CD122+ | 0.760 |
| Absolute Count of CD8+ T Cells | 0.760 |
| CD8+CD27+ | 0.750 |
| Polymorphonuclear Myeloid Cells | 0.737 |
| CD8+ T Cells | 0.737 |
| CD8+CXCR5+ | 0.640 |
| CD4+ T Cells | 0.613 |
| Monocyte-like Myeloid Cells | 0.600 |
| Absolute Count of B Lymphocytes | 0.447 |
| CD8+ Activated Effector Memory T Cells | 0.440 |
| CD8+CD137+ | 0.397 |
| CD8+ Activated Central Memory T Cells | 0.367 |
| CD4+CXCR3+ | 0.337 |
| CD8+ Effector Memory T Cells | 0.330 |
| Absolute Count of CD45+ | 0.327 |

## 嵌套验证

| 方案 | MAE | R² | OOF n |
|---|---:|---:|---:|
| 冻结原 10 项 + GP | 5.519 | 0.494 | 625 |
| 折内重新选择 + GP | 6.322 | 0.310 | 625 |

折内选择面板平均 8.76 个特征（范围 6–10）。

## 决策

**保留原 10 项面板（freeze_original_panel）**

重新选择在嵌套 CV 中没有优于冻结面板：fixed10_gp MAE=5.519/R²=0.494，selected_gp MAE=6.322/R²=0.310。保留原面板，避免选择不稳定和接口变更。

选中面板：

`cd8_t_cells_abs`, `cd8_naive_pct`, `cd8_central_memory_pct`, `cd4_activated_effector_memory_pct`, `cd8_cd122_pct`, `cx3cr1_cd27_pos_pct`, `cd4_cd278_pct`, `cd8_cxcr5_pct`, `classical_monocytes_pct`, `monocyte_like_myeloid_pct`

> 结论：在 125 例、单中心数据上，重新选择特征没有带来可信的性能提升；保留原 10 项面板，避免破坏可比性和输入接口。
