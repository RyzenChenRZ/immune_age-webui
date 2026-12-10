# API

Base URL: `http://127.0.0.1:8000`

所有响应为 JSON（错误也相同结构）；输入不落库、不记录。

## `GET /api/v1/meta`

返回模型版本、当前选中特征的定义/单位/训练分布、指标、区间覆盖率、示例输入和免责声明；当前 k 以 `features` 长度为准，不硬编码为 10。

```bash
curl -s http://127.0.0.1:8000/api/v1/meta | python -m json.tool
```

关键字段：

| 字段 | 说明 |
|---|---|
| `model.version` | artifact 版本 |
| `features[].key` | 请求中使用的稳定键名 |
| `features[].hard_min/hard_max` | 服务端硬边界 |
| `features[].p05/median/p95` | 训练队列分位数，仅作提示 |
| `metrics` | MAE、R²、区间覆盖、全局重要性 |
| `conformal` | 80%/90% 区间半宽与覆盖率 |
| `demo.input` | 合成示例输入（非真实患者；不是测试集调参） |

## `POST /api/v1/predict`

### 请求

```json
{
  "features": {
    "cd8_t_cells_pct": 39.5,
    "cd8_t_cells_abs": 474.0,
    "cd8_central_memory_pct": 15.3,
    "cd4_activated_effector_memory_pct": 0.8,
    "cd8_cd122_pct": 0.0,
    "cd8_cd27_pct": 52.7,
    "cx3cr1_cd27_pos_pct": 73.7,
    "cd4_cd278_pct": 4.16,
    "cd8_cxcr5_pct": 1.1,
    "classical_monocytes_pct": 6.25,
    "polymorphonuclear_myeloid_pct": 34.11
  },
  "chronological_age": 50,
  "locale": "zh"
}
```

- `features`：`GET /api/v1/meta` 返回的当前 k 个键必须全部提供；不能缺少、不能有额外键。单位、百分比母门、硬边界必须与实验室原始报告一致。
- `chronological_age`：可选，18–100；只用于计算“免疫年龄加速”，不进入模型。
- `locale`：`zh`（默认）或 `en`；影响错误/免责声明语言。

### 成功响应（200）

```json
{
  "model": {
    "version": "2.2.0",
    "target": "chronological_age",
    "trained_at": "2026-12-10T05:52:46+00:00",
    "n_samples": 125
  },
  "prediction": {
    "age": 42.45,
    "interval_80": [33.39, 51.51],
    "interval_90": [30.88, 54.02],
    "base_value": 38.11,
    "extrapolation": false,
    "training_age_range": [21.0, 66.0]
  },
  "acceleration": {
    "chronological_age": 50.0,
    "delta": -7.55,
    "status": "consistent",
    "comparison_interval": "80"
  },
  "contributions": [
    {
      "key": "cd8_central_memory_pct",
      "label_zh": "CD8⁺ 中央记忆 T 细胞",
      "label_en": "CD8⁺ Central Memory T Cells",
      "unit": "%",
      "value": 15.3,
      "shap": 3.726,
      "direction": "increase",
      "cohort_position": "typical",
      "p05": 4.34,
      "p95": 22.74,
      "rank": 1
    }
  ],
  "quality": {
    "reliability": "high",
    "ood": false,
    "ood_distance": 9.159,
    "flags": [],
    "interval_width_80": 18.12,
    "interval_width_90": 23.14
  },
  "disclaimer": "仅供研究与健康评估，不构成诊断或治疗建议。",
  "locale": "zh"
}
```

- `acceleration.status`：`older` / `younger` / `consistent`。
- `contributions` 按 `|shap|` 降序，恰好 k 项；`base_value + Σshap ≈ age`；k≤14。
- `quality.reliability`：`high` / `medium` / `low`。
- `quality.flags[].code`：`OUTSIDE_TYPICAL_RANGE`、`MULTIVARIATE_OOD`、`EXTRAPOLATION`。

### 错误（422）

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "输入不合法",
    "fields": [
      {
        "key": "cd8_naive_pct",
        "code": "OUT_OF_HARD_RANGE",
        "message_zh": "应在 0–100 之间。",
        "message_en": "Must be between 0 and 100."
      }
    ]
  }
}
```

字段级 code：

| code | 含义 |
|---|---|
| `MISSING_FEATURE` | 缺少必填键 |
| `UNKNOWN_FEATURE` | 多余键 |
| `NOT_A_NUMBER` | 非数字 |
| `NOT_FINITE` | NaN / Inf |
| `OUT_OF_HARD_RANGE` | 超出硬边界 |
| `MUST_BE_POSITIVE` | 绝对值必须 > 0 |
| `OUTSIDE_TYPICAL_RANGE` | 超出训练 p1–p99（软提示，仍返回 200） |

其他状态码：`503` 模型未就绪；`429` 仅在部署层启用限流时出现；`500` 内部错误（不返回堆栈）。

## 运维端点

- `GET /healthz` → `{"status":"ok","version":"2.2.0"}`
- `GET /readyz` → 模型加载成功时 200；失败时 503 并带 `detail`
- `GET /openapi.json` → OpenAPI schema（Web 文档页默认关闭，以减少 CSP 面）

## Python 客户端示例

```python
import requests

base = "http://127.0.0.1:8000"
meta = requests.get(f"{base}/api/v1/meta", timeout=10).json()
payload = {
    "features": meta["demo"]["input"],
    "chronological_age": 50,
    "locale": "zh",
}
result = requests.post(f"{base}/api/v1/predict", json=payload, timeout=10)
result.raise_for_status()
print(result.json()["prediction"])
```

> 生产环境请通过 HTTPS 反代提供服务；不要把含个人身份信息的日志或请求体写入访问日志。
