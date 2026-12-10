# 免疫年龄估计

[![CI](https://github.com/RyzenChenRZ/immune_age-webui/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RyzenChenRZ/immune_age-webui/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11--3.12-blue)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-2.2.0-blue)](https://github.com/RyzenChenRZ/immune_age-webui/releases)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

基于外周血免疫指标估计研究性免疫年龄的 Web 应用与 JSON API。

> **仅供研究与健康评估，不构成诊断或治疗建议。**
> 不用于疾病诊断、治疗、预后、保险或雇佣决策。

## 概述

应用使用高斯过程回归，根据 11 项外周血免疫指标估计实际年龄，并给出 80% 与 90% conformal 参考区间。可选的实龄输入仅用于计算免疫年龄加速，不进入模型。

每个预测同时返回精确 Shapley 贡献，满足：

```text
基线值 + 各指标贡献 = 预测值
```

主页提供计算器；模型说明、方法、常见问题与限制集中在 `/model-card`。

## 主要特性

- 免疫年龄、80%/90% 参考区间与免疫年龄加速
- 精确 Shapley 逐项贡献，不使用采样近似
- 分布外（OOD）、外推与可靠性提示
- 中英文界面
- FastAPI JSON API
- Docker 部署配置、GitHub Actions CI 与 pytest 测试

## 快速开始

需要 Python 3.11–3.12 与 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/RyzenChenRZ/immune_age-webui.git
cd immune_age-webui
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。

模型文件已包含在 `artifacts/`，运行应用不需要训练数据。

<details>
<summary>使用 pip 安装</summary>

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

</details>

## 使用

### Web

| 页面 | 说明 |
| --- | --- |
| `/` | 输入指标并查看预测、区间与逐项贡献 |
| `/model-card` | 模型卡、方法、FAQ 与适用范围 |

### API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/v1/meta` | 特征定义、训练分布、指标、示例输入 |
| `POST` | `/api/v1/predict` | 免疫年龄、区间、Shapley 贡献、OOD 与可靠性 |
| `GET` | `/healthz` | 存活检查 |
| `GET` | `/readyz` | 模型就绪检查 |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/demo_request.json
```

完整请求与响应格式见 [docs/API.md](docs/API.md)。

## 模型

- 输入：11 项外周血免疫指标，单位和百分比门控须与实验室报告一致
- 预处理：`StandardScaler`
- 模型：`GaussianProcessRegressor`（RBF 核与白噪声）
- 解释：精确 Shapley，基线为训练队列中位数
- 区间：对称 conformal 区间，有限样本分位数校准
- 输出：预测年龄、80%/90% 区间、Shapley 贡献、OOD 与可靠性标记

### 验证摘要

| 项目 | 结果 |
| --- | ---: |
| 队列 | 125 名健康成人，21–66 岁，单中心横断面 |
| 特征 | 11 项（候选 41 项） |
| 内部重复交叉验证 MAE | 5.52 岁 |
| 内部重复交叉验证 R² | 0.475 |
| 受试者级 MAE | 5.45 岁 |

这些指标来自内部交叉验证，不是独立外部验证。模型尚无外部、前瞻或多中心验证，不应将内部指标视为临床性能保证。

## 部署

### Docker

```bash
docker compose up -d --build
curl -f http://127.0.0.1:8000/readyz
```

镜像采用多阶段构建，以非 root 用户运行，使用只读根文件系统，并带健康检查。

### 直接运行

```bash
APP_ENV=production uv run --no-dev uvicorn app.main:app \
  --host 0.0.0.0 --port 8000
```

环境变量与反向代理配置见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

## 开发与复现

训练数据不随仓库发布。复现训练需要受控的本地原始数据。

```bash
uv run python -m scripts.make_deidentified_data
make audit
make adopt
make train
```

`make audit-minimal` 与 `make audit-full` 分别提供更轻量和更完整的特征选择审计。流程使用固定随机种子，不针对测试集调参。

### 测试

```bash
uv run pytest -q
uv run ruff check .
```

## 文档

| 内容 | 文档 |
| --- | --- |
| 模型卡、指标与限制 | [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| 验证协议 | [docs/PROTOCOL.md](docs/PROTOCOL.md) |
| 特征选择审计 | [docs/FEATURE_SELECTION.md](docs/FEATURE_SELECTION.md) |
| 数据字典 | [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) |
| API 契约 | [docs/API.md](docs/API.md) |
| 部署说明 | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |

## 项目结构

```text
app/        FastAPI 应用、Jinja 模板与静态资源
training/   特征定义、模型训练、校准、解释与 OOD
artifacts/  已验证模型与聚合审计结果
docs/       模型卡、协议、数据字典、API 与部署文档
tests/      pytest 测试
scripts/    脱敏、冒烟测试与生产启动
data/       本地数据目录（不提交队列数据）
```

## 适用范围与限制

- 单中心、横断面、健康成人队列；无独立外部验证
- 适用年龄 21–66 岁；范围外属于外推
- OOD 检查不能覆盖所有分布偏移
- 百分比指标必须使用与训练一致的母门
- 应用不持久化输入，不记录表单或预测结果
- 去标识化不等于匿名；年龄与稀有指标组合仍可能间接识别
- 不用于诊断、治疗、预后、保险或雇佣决策

## License

[MIT](LICENSE)
