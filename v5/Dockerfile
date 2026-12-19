# -*- Dockerfile -*-
# v5 咨询 Agent 服务镜像（FastAPI + 本地 embedding + FAISS + Redis 缓存 + 多 Agent）
#
# 构建：docker build -t ecom-consult:v5 .
# 运行：docker run -p 8000:8000 -e LLM_RERANK_API_KEY=xxx ecom-consult:v5
#
# 注意：构建时会把 bge-m3（约 2.2GB）下载进镜像，镜像约 3GB、首次构建较慢。
# 想避免大镜像，可删掉下面下载模型的 RUN，改为运行时挂载模型缓存卷。

FROM python:3.11-slim

WORKDIR /app

# 先装依赖，利用 Docker 层缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制代码
COPY . .

# 下载 embedding 模型到镜像（国内用 hf-mirror 加速）
ENV HF_ENDPOINT=https://hf-mirror.com
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

# 运行时离线加载本地模型
ENV HF_HUB_OFFLINE=1 \
    HF_HOME=/root/.cache/huggingface

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
