# Offline evaluation image: unit tests + retrieval/answer eval, no API keys or model downloads.
#   docker build -t rag-eval . && docker run --rm rag-eval
#   docker run --rm -e OPENAI_API_KEY rag-eval-llm python eval.py --generators extractive,openai
FROM python:3.11-slim
WORKDIR /app
ARG EXTRAS=""
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements.txt $( [ -n "$EXTRAS" ] && echo "-r requirements-$EXTRAS.txt" )
COPY . .
CMD ["sh", "-c", "python -m pytest -q && python eval.py --sweep"]
