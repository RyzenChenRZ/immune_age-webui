# 免疫年龄预测 Web 应用（v2.1）

基于外周血淋巴细胞亚群估计研究性免疫年龄。v2 重构修复了原应用的预处理断层，重建了可复现的训练、区间校准、精确 Shapley 解释和双语 Web UI。

主页只保留计算流程（输入 → 结果）；模型说明、方法、FAQ、局限和诊断图集中在 `/model-card`。

> **仅供研究与健康评估，不构成诊断或治疗建议。**

## 快速开始

前置：Python 3.11–3.12、[uv](https://docs.astral.sh/uv/)。

```bash
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

打开 <http://127.0.0.1:8000>。

模型 artifacts 已包含在 `artifacts/`。只有在重新训练时才需要执行训练命令。

如果目标机器没有 `uv`，可使用 `uv.lock` 导出的 `requirements.txt`：

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 项目结构

```text
app/                     FastAPI 应用、Jinja2 模板、静态 CSS/JS
artifacts/               model.joblib、metadata.json、metrics.json、conformal.json、模型卡
training/                数据加载、特征契约、训练/评估/校准/出图
data/                    本地数据目录（CSV 不提交；private/ 忽略）
data/private/            原始可识别数据（git-ignored，不进入部署）
docs/                    模型卡、数据字典、特征选择审计、API、部署
tests/                   pytest 测试
scripts/                 脱敏、生产启动、smoke test
pyproject.toml / uv.lock 依赖与锁定
requirements.txt        uv.lock 导出的运行时依赖（pip 备用）
Dockerfile             多阶段生产镜像
docker-compose.yml     单服务部署（只读根、healthcheck）
.github/workflows      CI（lint/test/docker build）
```

## 模型与数据

- 数据：125 名健康成人，年龄 21–66 岁；单中心、横断面。
- 输入：10 个冻结淋巴细胞亚群指标（见 `/model-card` 或 `docs/DATA_DICTIONARY.md`）。
- 特征选择：41 个候选指标做 bootstrap Lasso 稳定性选择 + 嵌套 CV 审计；重新选择在嵌套 CV 中变差，因此冻结原 10 项。详见 `docs/FEATURE_SELECTION.md`。
- 模型：`StandardScaler + GaussianProcessRegressor(kernel=ConstantKernel(10) * RBF(length_scale=1) + WhiteKernel(5), normalize_y=True)`。
- 验证：5×5 repeated CV，625 个 out-of-fold 预测。
- 性能：MAE **5.52 岁**（95% CI 5.22–5.84），R² **0.494**，均值基线 MAE 8.09。
- 区间：80% 覆盖率 80.0%，宽度 17.5 岁；90% 覆盖率 89.9%，宽度 21.8 岁；嵌套校准 90% 覆盖率 91.4%，宽度 23.4 岁。
- 解释：精确 Shapley（枚举 2^10 个子集，训练中位数为基线），满足“基线 + 各项贡献 = 预测值”。

这些数字来自 `artifacts/metadata.json` / `metrics.json`，不是单次留出集。区间较宽是 n=125、单中心的真实个体差异，不应把单点估计当作精确值。

## 重新训练

原始 Excel 与去标识化 CSV **均不随仓库发布**。训练前从受控数据源（伦理审批/数据共享协议）获取原始文件，放到 `data/private/source_raw.xlsx`，再生成去标识化 CSV：

```bash
uv run python -m scripts.make_deidentified_data
```

先跑特征选择审计（可选，但会生成 `artifacts/feature_selection.json` 和 `selected_features.json`）：

```bash
uv run python -m training.select_features
```

训练并写入 `artifacts/`：

```bash
uv run python -m training.train
```

训练脚本会：

1. 读取 `data/immune_age_deidentified.csv` 和 `artifacts/selected_features.json`；
2. 做 5×5 repeated CV；
3. 拟合最终 pipeline，计算 conformal 区间、OOD 阈值和精确 Shapley 全局重要性；
4. 写 `model.joblib`、`metadata.json`、`metrics.json`、`conformal.json`、`model_card.md`；
5. 生成 `docs/MODEL_CARD.md`、`docs/DATA_DICTIONARY.md` 和 `artifacts/figures/`。

> 训练脚本固定 `random_state=42`，不做随机种子搜索，不用测试集调参。

## 测试与代码质量

```bash
uv run pytest
uv run ruff check .
```

测试覆盖：artifact SHA256、特征顺序、scaler 非恒等、黄金预测、Shapley 可加性、区间顺序、输入边界、OOD、API 422/404、CSP、双语页面、模型卡。

## 生产运行

### Docker（推荐）

```bash
cp .env.example .env   # 可选；compose 已内置默认值
docker compose up -d --build
curl -f http://127.0.0.1:8000/readyz
```

镜像为多阶段构建、非 root、只读根文件系统、内置 healthcheck；不包含 `data/`、`docs/`、`tests/` 或原始数据。

### 直接运行（Linux）

```bash
uv sync --no-dev
uv run --no-dev gunicorn app.main:app \
  -k uvicorn.workers.UvicornWorker \
  -w 2 -b 0.0.0.0:8000 \
  --timeout 60 \
  --access-logfile - --error-logfile -
```

### 直接运行（Windows）

```powershell
uv run --no-dev uvicorn app.main:app --host 0.0.0.0 --port 8000
```

或使用 `scripts/run_prod.sh`（Linux）。环境变量见 `.env.example`：

| 变量 | 默认 | 说明 |
|---|---|---|
| `APP_ENV` | `development` | `production` 时启用 HSTS |
| `APP_PORT` | `8000` | 监听端口 |
| `APP_WORKERS` | `2` | Gunicorn worker 数 |
| `MODEL_DIR` | `artifacts` | artifact 目录 |
| `LOG_LEVEL` | `info` | 日志级别 |

健康检查：

```bash
curl -f http://127.0.0.1:8000/healthz
curl -f http://127.0.0.1:8000/readyz
```

生产部署、Nginx 反代、模型更新/回滚见 `docs/DEPLOYMENT.md`。

## API

- `GET /api/v1/meta` — 特征定义、单位、训练分布、指标、免责声明。
- `POST /api/v1/predict` — 预测年龄、80%/90% 区间、Shapley 贡献、OOD/可靠性。
- `GET /healthz` / `GET /readyz` — 存活/就绪。
- `GET /` — 预测页面；`GET /model-card` — 模型卡。

示例：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/demo_request.json
```

完整契约见 `docs/API.md`。

## 隐私

- 原始 Excel（含姓名、日期、序号）只在 `data/private/`，已被 `.gitignore` 忽略，不进入部署。
- `data/immune_age_deidentified.csv` 已删除直接标识符、打乱行顺序并重新分配研究编号，但**不提交到 GitHub**；需要训练时从受控数据源本地生成。
- 应用不写数据库、不记录输入；日志只记录方法、路径、状态、延迟、模型版本。
- 主题/语言偏好仅存于浏览器 `localStorage`。
- 去标识化数据仍可能因年龄和稀有检验组合存在间接识别风险，外部分享前请遵循伦理审批。

## 已知限制

- 单中心、横断面、125 名健康成人，无外部验证。
- 适用年龄 21–66 岁；范围外属于外推，页面会提示。
- 90% 区间约 ±11 岁，个体差异大。
- 不能用于疾病诊断、治疗决策、保险/雇佣决策。
- 百分比指标的母门（淋巴细胞 / CD4⁺ / CD8⁺ / 单核细胞 / 白细胞）以实验室原始报告为准。

## License

MIT。见 `LICENSE`。
