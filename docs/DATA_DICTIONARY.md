# 数据字典

列名使用稳定 ASCII key；原始中文列名仅用于生成去标识化 CSV。

| key | 中文名 | English | 单位 | 进入模型 | 训练 p5 / 中位数 / p95 |
|---|---|---|---|---|---|
| `t_lymphocytes_pct` | T淋巴细胞 | T Lymphocytes | % | 否 | — |
| `cd4_t_cells_pct` | T辅助/诱导淋巴细胞（Th） | CD4+ T Cells | % | 否 | — |
| `cd8_t_cells_pct` | T杀伤/抑制性淋巴细胞（Ts） | CD8+ T Cells | % | 否 | — |
| `b_lymphocytes_pct` | B淋巴细胞 | B Lymphocytes | % | 否 | — |
| `nk_cells_pct` | NK细胞 | NK Cells | % | 否 | — |
| `t_lymphocytes_abs` | T淋巴细胞绝对值 | Absolute Count of T Lymphocytes | cells/µL | 否 | — |
| `cd4_t_cells_abs` | Th绝对值 | Absolute Count of CD4+ T Cells | cells/µL | 否 | — |
| `cd8_t_cells_abs` | Ts绝对值 | Absolute Count of CD8+ T Cells | cells/µL | 是 | 307.8 / 640.0 / 1095.0 |
| `b_lymphocytes_abs` | B淋巴细胞绝对值 | Absolute Count of B Lymphocytes | cells/µL | 否 | — |
| `nk_cells_abs` | NK细胞绝对值 | Absolute Count of NK Cells | cells/µL | 否 | — |
| `cd4_naive_pct` | CD4+纯真T细胞 | CD4+ Naive T Cells | % | 否 | — |
| `cd8_naive_pct` | CD8+纯真T细胞 | CD8+ Naive T Cells | % | 是 | 9.84 / 29.9 / 55.98 |
| `cd4_effector_memory_pct` | CD4+效应记忆T细胞 | CD4+ Effector Memory T Cells | % | 否 | — |
| `cd4_central_memory_pct` | CD4+中央记忆T细胞 | CD4+ Central Memory T Cells | % | 否 | — |
| `cd8_effector_memory_pct` | CD8+效应记忆T细胞 | CD8+ Effector Memory T Cells | % | 否 | — |
| `cd8_central_memory_pct` | CD8+中央记忆T细胞 | CD8+ Central Memory T Cells | % | 是 | 4.34 / 10.2 / 22.74 |
| `cd4_activated_effector_memory_pct` | CD4+活化效应记忆T细胞 | CD4+ Activated Effector Memory T Cells | % | 是 | 0.22 / 1.2 / 3.66 |
| `cd4_activated_central_memory_pct` | CD4+活化中央记忆T细胞 | CD4+ Activated Central Memory T Cells | % | 否 | — |
| `cd8_activated_effector_memory_pct` | CD8+活化效应记忆T细胞 | CD8+ Activated Effector Memory T Cells | % | 否 | — |
| `cd8_activated_central_memory_pct` | CD8+活化中央记忆T细胞 | CD8+ Activated Central Memory T Cells | % | 否 | — |
| `cd8_cd39_pct` | CD8+CD39+ | CD8+CD39+ | % | 否 | — |
| `cd8_pd1_pct` | CD8+PD1+ | CD8+PD1+ | % | 否 | — |
| `cd8_cd122_pct` | CD8+CD122+ | CD8+CD122+ | % | 是 | 0.0 / 0.0 / 0.1 |
| `cd8_cd28_pct` | CD8+CD28+ | CD8+CD28+ | % | 否 | — |
| `cd8_cd27_pct` | CD8+CD27+ | CD8+CD27+ | % | 否 | — |
| `cd27_cd28_neg_pct` | CD27-CD28- | CD27-CD28- | % | 否 | — |
| `cd8_cx3cr1_pct` | CD8+CX3CR1+ | CD8+CX3CR1+ | % | 否 | — |
| `cx3cr1_cd27_neg_pct` | CX3CR1-CD27- | CX3CR1-CD27- | % | 否 | — |
| `cx3cr1_cd27_pos_pct` | CX3CR1-CD27+ | CX3CR1-CD27+ | % | 是 | 31.56 / 60.0 / 84.34 |
| `treg_pct` | Treg | Treg | % | 否 | — |
| `cd4_cd278_pct` | CD4+CD278+ | CD4+CD278+ | % | 是 | 2.318 / 6.21 / 13.942 |
| `cd4_cxcr3_pct` | CD4+CXCR3+ | CD4+CXCR3+ | % | 否 | — |
| `cd4_cxcr5_pct` | CD4+CXCR5+ | CD4+CXCR5+ | % | 否 | — |
| `cd8_cd137_pct` | CD8+CD137+ | CD8+CD137+ | % | 否 | — |
| `cd8_cxcr5_pct` | CD8+CXCR5+ | CD8+CXCR5+ | % | 是 | 0.076 / 0.59 / 2.634 |
| `classical_monocytes_pct` | 经典单核细胞 | Classical Monocytes | % | 是 | 5.032 / 7.16 / 11.034 |
| `monocyte_like_myeloid_pct` | 单核类髓系细胞 | Monocyte-like Myeloid Cells | % | 是 | 0.0 / 0.11 / 0.508 |
| `polymorphonuclear_myeloid_pct` | 多形核髓系细胞 | Polymorphonuclear Myeloid Cells | % | 否 | — |
| `cd14_cd40_pct` | CD14+CD40+/CD14+ | CD14+CD40+/CD14+ | % | 否 | — |
| `cd45_lin_neg_pct` | CD45+LIN- | CD45+LIN- | % | 否 | — |
| `cd45_abs` | CD45+绝对值 | Absolute Count of CD45+ | cells/µL | 否 | — |

> 百分比指标的母门（淋巴细胞 / CD4⁺ / CD8⁺ / 单核细胞 / 白细胞）需以实验室原始报告为准。
> 去标识化只删除直接标识符，不改变检验数值。
