# 部署（Docker / 直接运行）

应用是标准 ASGI 服务，提供两种部署方式：

- **Docker（推荐）**：多阶段构建、非 root、只读根文件系统、healthcheck。
- **直接运行**：`uv + gunicorn/uvicorn`，适合已有 Python 环境或 Windows 内网。

## 0. Docker 快速开始

```bash
docker compose up -d --build
curl -f http://127.0.0.1:8000/readyz
```

镜像只复制 `app/` 与 `artifacts/`，不会包含 `data/`、`docs/`、`tests/` 或原始 Excel。`docker-compose.yml` 已内置生产环境变量；无需 `.env` 即可启动。

查看日志：

```bash
docker compose logs -f web
```

停止/更新：

```bash
docker compose down
docker compose up -d --build
```

## 1. 直接运行前置

- Python 3.11–3.12
- [uv](https://docs.astral.sh/uv/)
- 2 GB 内存即可；模型与依赖较小
- Linux 生产建议 2 个 Gunicorn worker

## 2. 安装

```bash
git clone <your-repo>
cd immune_age-webui
uv sync --no-dev
```

`artifacts/` 必须包含：

```text
model.joblib
metadata.json
metrics.json
conformal.json
model_card.md
feature_selection.json
selected_features.json
figures/            # 可选，模型卡诊断图
```

应用启动时会校验 `metadata.json` 的 schema、特征顺序、sklearn 版本和 `model.joblib` 的 SHA256；不一致会拒绝加载，`/readyz` 返回 503。

## 3. 环境变量

复制 `.env.example`：

```bash
cp .env.example .env
```

| 变量 | 默认 | 生产建议 |
|---|---|---|
| `APP_ENV` | `development` | `production`（启用 HSTS） |
| `APP_PORT` | `8000` | 由反代决定 |
| `APP_WORKERS` | `2` | 2–4（CPU 核数内） |
| `MODEL_DIR` | `artifacts` | 绝对路径亦可 |
| `LOG_LEVEL` | `info` | `info` |

## 4. 启动

### Linux（推荐）

```bash
uv run --no-dev gunicorn app.main:app \
  -k uvicorn.workers.UvicornWorker \
  -w "${APP_WORKERS:-2}" \
  -b "0.0.0.0:${APP_PORT:-8000}" \
  --timeout 60 \
  --access-logfile - --error-logfile -
```

或：

```bash
chmod +x scripts/run_prod.sh
./scripts/run_prod.sh
```

### Windows

```powershell
uv run --no-dev uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Windows 没有 Gunicorn；如需多进程可用 Waitress/Windows 服务包装，或部署到 Linux。

### systemd 示例（Linux）

`/etc/systemd/system/immune-age.service`：

```ini
[Unit]
Description=Immune Age Web
After=network.target

[Service]
User=immuneage
WorkingDirectory=/opt/immune-age-webui
EnvironmentFile=/opt/immune-age-webui/.env
ExecStart=/opt/immune-age-webui/.venv/bin/gunicorn app.main:app \
  -k uvicorn.workers.UvicornWorker -w 2 -b 127.0.0.1:8000 \
  --timeout 60 --access-logfile - --error-logfile -
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now immune-age
```

## 5. 反向代理（Nginx 示例）

```nginx
server {
    listen 443 ssl http2;
    server_name immuneage.example.org;

    ssl_certificate     /etc/letsencrypt/live/immuneage.example.org/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/immuneage.example.org/privkey.pem;

    client_max_body_size 64k;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 60s;
    }
}
```

Gunicorn/Uvicorn 不处理 TLS；请让 Nginx/Caddy/公司网关终止 TLS。应用自身已设置 CSP、`X-Content-Type-Options`、`X-Frame-Options`、`Referrer-Policy`。

## 6. 健康检查与监控

```bash
curl -f http://127.0.0.1:8000/healthz
curl -f http://127.0.0.1:8000/readyz
```

- `/healthz`：进程存活。
- `/readyz`：模型/元数据/SHA256/解释器加载成功；失败返回 503 和原因。
- 日志为单行文本：方法、路径、状态、耗时、request id、模型版本；**不记录请求体/表单值**。

建议外部监控每 30s 检查 `/readyz`，并在错误率/延迟异常时告警。

## 7. 模型更新与回滚

1. 在训练环境运行 `uv run python -m training.train`，生成新的 `artifacts/`。
2. 跑 `uv run pytest` 和 `scripts/smoke.py`。
3. 将 `artifacts/` 发布到服务器（新目录或原子替换），重启服务。
4. 保留上一版 `artifacts/` 与代码 tag；回滚时指回旧目录并重启。

由于启动时校验 SHA256/版本，旧代码加载新 artifact 或反之会 fail fast，不会静默产生错误预测。

## 8. 安全与隐私

- 原始 Excel 只在 `data/private/`，不进入部署；`data/private/` 已被 `.gitignore` 忽略。
- 应用不写数据库、不持久化输入；无 cookie；仅 `localStorage` 存主题/语言。
- 生产建议：
  - 只暴露反代 443，应用端口绑定 127.0.0.1；
  - 限制请求体 64KB；
  - 在反代层加限流；
  - 每月更新依赖并重建环境；
  - 如需内网访问控制，在反代层加 SSO/VPN，不要依赖应用自身鉴权（当前无登录）。
- 去标识化数据仍有间接识别风险；外部分享前遵循伦理审批。

## 9. 镜像与运行时说明

- `Dockerfile` 为多阶段构建：builder 只装运行依赖，runtime 只保留 `.venv`、`app/`、`artifacts/`。
- runtime 安装 `libgomp1`（scikit-learn 的 OpenMP 运行时）。
- 非 root 用户（uid 10001）；compose 使用只读根文件系统与 `/tmp` tmpfs。
- 不使用 `data/`、`docs/`、`tests/`、`legacy/`；原始数据不会进入镜像。
- 模型是 GP + 精确 Shapley，运行时不需要 `shap`/numba。
- 健康检查：`/healthz` 存活，`/readyz` 校验模型、metadata、SHA256 和解释器已加载。
