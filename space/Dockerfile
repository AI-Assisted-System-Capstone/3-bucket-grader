# Hugging Face Space (Docker SDK) for the hosted demo. Built from the files
# space/deploy.py uploads; the data and models come from a private dataset
# repo at startup (space/start.sh), never from this image.
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY analyst_app/frontend/package.json analyst_app/frontend/package-lock.json ./
RUN npm ci --silent
COPY analyst_app/frontend/ ./
RUN npm run build --silent

FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY space/requirements.txt ./space-requirements.txt
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    || pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r space-requirements.txt
ENV HF_HOME=/home/user/hf
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')" \
 && chown -R user /home/user/hf
COPY --chown=user . .
COPY --chown=user --from=frontend /frontend/dist analyst_app/frontend/dist
USER user
EXPOSE 7860
CMD ["bash", "space/start.sh"]
