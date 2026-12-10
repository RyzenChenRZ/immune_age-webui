"""Canonical feature schema and column mapping.

The raw Excel uses Chinese column names.  All code after the anonymisation step
uses stable ASCII keys so that the model, API, CSV and tests share one contract.
"""

from __future__ import annotations

# Raw Chinese column -> canonical key.  Identifier columns are handled separately.
RAW_TO_KEY: dict[str, str] = {
    "T淋巴细胞": "t_lymphocytes_pct",
    "T辅助/诱导淋巴细胞（Th）": "cd4_t_cells_pct",
    "T杀伤/抑制性淋巴细胞（Ts）": "cd8_t_cells_pct",
    "B淋巴细胞": "b_lymphocytes_pct",
    "NK细胞": "nk_cells_pct",
    "T淋巴细胞绝对值": "t_lymphocytes_abs",
    "Th绝对值": "cd4_t_cells_abs",
    "Ts绝对值": "cd8_t_cells_abs",
    "B淋巴细胞绝对值": "b_lymphocytes_abs",
    "NK细胞绝对值": "nk_cells_abs",
    "CD4+纯真T细胞": "cd4_naive_pct",
    "CD8+纯真T细胞": "cd8_naive_pct",
    "CD4+效应记忆T细胞": "cd4_effector_memory_pct",
    "CD4+中央记忆T细胞": "cd4_central_memory_pct",
    "CD8+效应记忆T细胞": "cd8_effector_memory_pct",
    "CD8+中央记忆T细胞": "cd8_central_memory_pct",
    "CD4+活化效应记忆T细胞": "cd4_activated_effector_memory_pct",
    "CD4+活化中央记忆T细胞": "cd4_activated_central_memory_pct",
    "CD8+活化效应记忆T细胞": "cd8_activated_effector_memory_pct",
    "CD8+活化中央记忆T细胞": "cd8_activated_central_memory_pct",
    "CD8+CD39+": "cd8_cd39_pct",
    "CD8+PD1+": "cd8_pd1_pct",
    "CD8+CD122+": "cd8_cd122_pct",
    "CD8+CD28+": "cd8_cd28_pct",
    "CD8+CD27+": "cd8_cd27_pct",
    "CD27-CD28-": "cd27_cd28_neg_pct",
    "CD8+CX3CR1+": "cd8_cx3cr1_pct",
    "CX3CR1-CD27-": "cx3cr1_cd27_neg_pct",
    "CX3CR1-CD27+": "cx3cr1_cd27_pos_pct",
    "Treg": "treg_pct",
    "CD4+CD278+": "cd4_cd278_pct",
    "CD4+CXCR3+": "cd4_cxcr3_pct",
    "CD4+CXCR5+": "cd4_cxcr5_pct",
    "CD8+CD137+": "cd8_cd137_pct",
    "CD8+CXCR5+": "cd8_cxcr5_pct",
    "经典单核细胞": "classical_monocytes_pct",
    "单核类髓系细胞": "monocyte_like_myeloid_pct",
    "多形核髓系细胞": "polymorphonuclear_myeloid_pct",
    "CD14+CD40+/CD14+": "cd14_cd40_pct",
    "CD45+LIN-": "cd45_lin_neg_pct",
    "CD45+绝对值": "cd45_abs",
}

KEY_TO_ZH: dict[str, str] = {key: raw for raw, key in RAW_TO_KEY.items()}

KEY_TO_EN: dict[str, str] = {
    "t_lymphocytes_pct": "T Lymphocytes",
    "cd4_t_cells_pct": "CD4+ T Cells",
    "cd8_t_cells_pct": "CD8+ T Cells",
    "b_lymphocytes_pct": "B Lymphocytes",
    "nk_cells_pct": "NK Cells",
    "t_lymphocytes_abs": "Absolute Count of T Lymphocytes",
    "cd4_t_cells_abs": "Absolute Count of CD4+ T Cells",
    "cd8_t_cells_abs": "Absolute Count of CD8+ T Cells",
    "b_lymphocytes_abs": "Absolute Count of B Lymphocytes",
    "nk_cells_abs": "Absolute Count of NK Cells",
    "cd4_naive_pct": "CD4+ Naive T Cells",
    "cd8_naive_pct": "CD8+ Naive T Cells",
    "cd4_effector_memory_pct": "CD4+ Effector Memory T Cells",
    "cd4_central_memory_pct": "CD4+ Central Memory T Cells",
    "cd8_effector_memory_pct": "CD8+ Effector Memory T Cells",
    "cd8_central_memory_pct": "CD8+ Central Memory T Cells",
    "cd4_activated_effector_memory_pct": "CD4+ Activated Effector Memory T Cells",
    "cd4_activated_central_memory_pct": "CD4+ Activated Central Memory T Cells",
    "cd8_activated_effector_memory_pct": "CD8+ Activated Effector Memory T Cells",
    "cd8_activated_central_memory_pct": "CD8+ Activated Central Memory T Cells",
    "cd8_cd39_pct": "CD8+CD39+",
    "cd8_pd1_pct": "CD8+PD1+",
    "cd8_cd122_pct": "CD8+CD122+",
    "cd8_cd28_pct": "CD8+CD28+",
    "cd8_cd27_pct": "CD8+CD27+",
    "cd27_cd28_neg_pct": "CD27-CD28-",
    "cd8_cx3cr1_pct": "CD8+CX3CR1+",
    "cx3cr1_cd27_neg_pct": "CX3CR1-CD27-",
    "cx3cr1_cd27_pos_pct": "CX3CR1-CD27+",
    "treg_pct": "Treg",
    "cd4_cd278_pct": "CD4+CD278+",
    "cd4_cxcr3_pct": "CD4+CXCR3+",
    "cd4_cxcr5_pct": "CD4+CXCR5+",
    "cd8_cd137_pct": "CD8+CD137+",
    "cd8_cxcr5_pct": "CD8+CXCR5+",
    "classical_monocytes_pct": "Classical Monocytes",
    "monocyte_like_myeloid_pct": "Monocyte-like Myeloid Cells",
    "polymorphonuclear_myeloid_pct": "Polymorphonuclear Myeloid Cells",
    "cd14_cd40_pct": "CD14+CD40+/CD14+",
    "cd45_lin_neg_pct": "CD45+LIN-",
    "cd45_abs": "Absolute Count of CD45+",
}

# Display labels for the currently selected model inputs (the API/UI contract).
PANEL: list[dict[str, object]] = [
    {
        "key": "cd8_t_cells_abs",
        "label_zh": "CD8⁺ T 细胞绝对计数",
        "label_en": "Absolute Count of CD8⁺ T Cells",
        "unit": "cells/µL",
        "group": "cd8",
        "hard_min": 0.0,
        "hard_max": 5000.0,
        "allow_zero": False,
        "step": 1.0,
    },
    {
        "key": "cd8_naive_pct",
        "label_zh": "CD8⁺ 纯真 T 细胞",
        "label_en": "CD8⁺ Naive T Cells",
        "unit": "%",
        "group": "cd8",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
    {
        "key": "cd8_central_memory_pct",
        "label_zh": "CD8⁺ 中央记忆 T 细胞",
        "label_en": "CD8⁺ Central Memory T Cells",
        "unit": "%",
        "group": "cd8",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
    {
        "key": "cd4_activated_effector_memory_pct",
        "label_zh": "CD4⁺ 活化效应记忆 T 细胞",
        "label_en": "CD4⁺ Activated Effector Memory T Cells",
        "unit": "%",
        "group": "cd4",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
    {
        "key": "cd8_cd122_pct",
        "label_zh": "CD8⁺CD122⁺",
        "label_en": "CD8⁺CD122⁺",
        "unit": "%",
        "group": "cd8",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
    {
        "key": "cx3cr1_cd27_pos_pct",
        "label_zh": "CX3CR1⁻CD27⁺",
        "label_en": "CX3CR1⁻CD27⁺",
        "unit": "%",
        "group": "cd8",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
    {
        "key": "cd4_cd278_pct",
        "label_zh": "CD4⁺CD278⁺",
        "label_en": "CD4⁺CD278⁺",
        "unit": "%",
        "group": "cd4",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
    {
        "key": "cd8_cxcr5_pct",
        "label_zh": "CD8⁺CXCR5⁺",
        "label_en": "CD8⁺CXCR5⁺",
        "unit": "%",
        "group": "cd8",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
    {
        "key": "classical_monocytes_pct",
        "label_zh": "经典单核细胞",
        "label_en": "Classical Monocytes",
        "unit": "%",
        "group": "myeloid",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
    {
        "key": "monocyte_like_myeloid_pct",
        "label_zh": "单核样髓系细胞",
        "label_en": "Monocyte-like Myeloid Cells",
        "unit": "%",
        "group": "myeloid",
        "hard_min": 0.0,
        "hard_max": 100.0,
        "allow_zero": True,
        "step": 0.01,
    },
]

PANEL_KEYS: list[str] = [str(f["key"]) for f in PANEL]

GROUPS: dict[str, dict[str, str]] = {
    "cd8": {"label_zh": "CD8⁺ T 细胞", "label_en": "CD8⁺ T cells"},
    "cd4": {"label_zh": "CD4⁺ T 细胞", "label_en": "CD4⁺ T cells"},
    "myeloid": {"label_zh": "髓系与衰老相关指标", "label_en": "Myeloid & aging-related markers"},
    "lymphocyte": {"label_zh": "淋巴细胞总量与其他亚群", "label_en": "Lymphocyte totals & other subsets"},
}

UNIT_BY_KEY: dict[str, str] = {
    key: ("cells/µL" if key.endswith("_abs") else "%") for key in RAW_TO_KEY.values()
}


def _group_for(key: str) -> str:
    if key.startswith("cd8_") or key.startswith("cx3cr1_") or key == "cd27_cd28_neg_pct":
        return "cd8"
    if key.startswith("cd4_") or key.startswith("treg"):
        return "cd4"
    if (
        key.startswith("classical_monocytes")
        or key.startswith("monocyte_like")
        or key.startswith("polymorphonuclear")
        or key.startswith("cd14_")
        or key.startswith("cd45_")
    ):
        return "myeloid"
    return "lymphocyte"


def _gating(key: str) -> str:
    """Human-readable parent population; original-lab wording takes precedence."""
    if key.endswith("_abs"):
        return "absolute count; no percentage parent gate"
    if key in {
        "t_lymphocytes_pct",
        "cd4_t_cells_pct",
        "cd8_t_cells_pct",
        "b_lymphocytes_pct",
        "nk_cells_pct",
    }:
        return "lymphocytes; confirm denominator in original lab report"
    if key == "cd14_cd40_pct":
        return "CD14+ cells; numerator CD14+CD40+"
    if key == "cd45_lin_neg_pct":
        return "CD45+ leukocytes; numerator lineage-negative CD45+ cells"
    if key in {
        "classical_monocytes_pct",
        "monocyte_like_myeloid_pct",
        "polymorphonuclear_myeloid_pct",
    }:
        return "monocyte/myeloid parent population per original lab report"
    if key == "cd27_cd28_neg_pct" or key.startswith("cd8_") or key.startswith("cx3cr1_"):
        return "CD8+ T cells"
    if key == "cd4_cxcr3_pct" or key == "cd4_cxcr5_pct" or key.startswith("cd4_") or key.startswith("treg"):
        return "CD4+ T cells"
    return "parent population per original lab report"


_ABSOLUTE_HARD_MAX = {
    "t_lymphocytes_abs": 20000.0,
    "cd4_t_cells_abs": 10000.0,
    "cd8_t_cells_abs": 5000.0,
    "b_lymphocytes_abs": 5000.0,
    "nk_cells_abs": 10000.0,
    "cd45_abs": 50000.0,
}

_PANEL_BY_KEY = {str(spec["key"]): spec for spec in PANEL}

FEATURE_SPECS: dict[str, dict] = {}
for _key in RAW_TO_KEY.values():
    if _key in _PANEL_BY_KEY:
        _spec = dict(_PANEL_BY_KEY[_key])
    else:
        _unit = UNIT_BY_KEY[_key]
        _is_abs = _unit == "cells/µL"
        _spec = {
            "key": _key,
            "label_zh": KEY_TO_ZH[_key],
            "label_en": KEY_TO_EN[_key],
            "unit": _unit,
            "group": _group_for(_key),
            "hard_min": 0.0,
            "hard_max": _ABSOLUTE_HARD_MAX.get(_key, 10000.0) if _is_abs else 100.0,
            "allow_zero": not _is_abs,
            "step": 1.0 if _is_abs else 0.01,
        }
    _spec["gating"] = _gating(_key)
    FEATURE_SPECS[_key] = _spec


# Raw identifier columns and their target names.
IDENTIFIER_COLUMNS = {
    "序号": "subject_id_raw",
    "日期": "date",
    "姓名": "name",
    "性别": "sex",
    "年龄": "age",
}

TARGET_COLUMN = "age"
