# The whole analyst app in one container. Use docker compose up (docker-compose.yml).
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY analyst_app/frontend/package.json analyst_app/frontend/package-lock.json ./
RUN npm ci --silent
COPY analyst_app/frontend/ ./
RUN npm run build --silent

FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt reqs/repo.txt
COPY analyst_app/requirements.txt reqs/app.txt
# CPU-only PyTorch keeps the image several GB smaller than the default CUDA build.
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r reqs/repo.txt -r reqs/app.txt
COPY . .
COPY --from=frontend /frontend/dist analyst_app/frontend/dist
ENV PYTHONPATH=/app/analyst_app HF_HOME=/cache/huggingface MIDAS_DATABASE=/state/midas.sqlite3
EXPOSE 8000
ENTRYPOINT ["docker/entrypoint.sh"]
