# Agentic RAG Governance Assistant: one container running the Streamlit app on :8501.
#   docker build -t govassist .
#   docker run --rm -p 8501:8501 govassist
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    ANONYMIZED_TELEMETRY=False \
    LLM_PROVIDER=ollama \
    LLM_MODEL=llama3.2:3b \
    OLLAMA_BASE_URL=http://host.docker.internal:11434

WORKDIR /app

# CPU-only torch first, so sentence-transformers does not pull the CUDA wheels (GBs).
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

# Bake the embedding model into the image: no download at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY .streamlit/ .streamlit/
COPY govassist/ govassist/
COPY data/ data/
COPY eval/ eval/
COPY loadtest/ loadtest/
COPY start.sh .
RUN chmod +x start.sh

EXPOSE 8501
# start.sh builds the index into ./.chroma on first start, then runs Streamlit.
ENTRYPOINT ["./start.sh"]
