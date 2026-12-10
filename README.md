# 免疫年龄预测 Web 应用

[![CI](https://github.com/RyzenChenRZ/immune_age-webui/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RyzenChenRZ/immune_age-webui/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11--3.12-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

从外周血免疫指标估计**研究性免疫年龄**的 FastAPI + WebUI。

> **仅供研究与健康评估，不构成诊断或治疗建议。**
> 不用于疾病诊断、治疗、保险、雇佣或其他个体决策。

## 功能

- 免疫年龄估计与 80%/90% conformal 参考区间
- 可选实际年龄输入，计算“免疫年龄加速”
- Exact Shapley 逐项贡献：`基线 + Σ贡献 = 预测值`
- OOD、外推和可靠性提示
- 中英文界面；主页仅计算，方法与限制集中在 `/model-card`
- JSON API、Docker 部署、CI 和测试

## 快速开始

需要 Python 3.11–3.12 和 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/RyzenChenRZ/immune_age-webui.git
cd immune_age-webui

uv sync
uv run uvicorn app.main:app --reload --port 8000
```

打开 <http://127.0.0.1:8000>。模型 artifacts 已包含在 `artifacts/`，运行应用不需要队列数据。

<details>
<summary>没有 uv？使用 pip</summary>

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

</details>

## 文档

| 内容 | 文档 |
|---|---|
| 模型卡、指标、限制 | [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| 特征选择与验证协议 | [docs/PROTOCOL.md](docs/PROTOCOL.md) |
| 完整选择审计 | [docs/FEATURE_SELECTION.md](docs/FEATURE_SELECTION.md) |
| 数据字典与 41 个候选 | [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) |
| API 契约 | [docs/API.md](docs/API.md) |
| 部署说明 | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |

## API

| Method | Path | 说明 |
|---|---|---|
| `GET` | `/api/v1/meta` | 当前特征、单位、训练分布、指标与示例输入 |
| `POST` | `/api/v1/predict` | 免疫年龄、区间、Shapley 贡献、OOD/可靠性 |
| `GET` | `/healthz` | 存活检查 |
| `GET` | `/readyz` | 模型就绪检查 |
| `GET` | `/model-card` | 模型卡、方法、FAQ 与限制 |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/demo_request.json
```

完整字段与错误码见 [docs/API.md](docs/API.md)。

## 模型与验证

- 单中心、横断面健康成人队列，n=125，年龄 21–66；**无独立外部验证**。
- 41 个候选实验室指标；当前生产面板 **11 项**，由 nested Lasso stability 程序选出。
- `StandardScaler + GaussianProcessRegressor`；symmetric conformal 区间；exact Shapley。
- 5×5 repeated CV，625 个 repeated-OOF 预测（不是 625 个独立受试者）。
- 当前面板 conditional：MAE **5.52 岁**，R² **0.475**，per-subject MAE **5.45 岁**。
- 选择程序的 nested 估计：MAE **6.60 岁**。Conditional 与 nested 不可混用；两者都不是外部验证。
- 面板采纳是程序级比较后的研究性决定，不代表原面板已被证明更差。

## 重新训练

原始 Excel 与去标识化 CSV **不随仓库发布**；训练需要受控的本地数据。

```bash
uv run python -m scripts.make_deidentified_data

make audit        # 13-scenario nested audit
make adopt        # 采纳程序级推荐面板
make train
```

可选：

```bash
make audit-minimal   # 低算力，3 scenarios
make audit-full      # 22 scenarios，需要更多算力
```

固定随机种子；无 test-set tuning；无 random-state searching。

## 生产运行

```bash
APP_ENV=production uv run --no-dev uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Docker：

```bash
docker compose up -d --build
curl -f http://127.0.0.1:8000/readyz
```

Docker 镜像为多阶段构建、非 root、只读根文件系统，并带 healthcheck。详见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

## 测试

```bash
uv run pytest -q
uv run ruff check .
```

## 项目结构

```text
app/        FastAPI、Jinja 模板、静态资源
training/   特征 schema、特征选择、嵌套 CV、校准、解释、OOD
artifacts/  已验证模型与聚合审计输出（不含队列数据）
docs/       模型卡、协议、数据字典、API、部署
tests/      pytest
scripts/    脱敏、smoke、生产启动
data/       本地数据目录（不提交原始或去标识化队列数据）
```

## 隐私与限制

- 应用不持久化输入，不记录表单或预测结果。
- 去标识化不等于匿名；年龄与稀有指标组合仍可能间接识别。
- 单中心、横断面；无外部、前瞻或多中心验证；OOD 检查不保证覆盖所有分布偏移。
- 百分比指标必须保持原始母门；单位（`%` / `cells/µL`）需与实验室报告一致。
- 不用于诊断、治疗、预后、保险或雇佣决策。

## License

MIT。见 [LICENSE](LICENSE)。
