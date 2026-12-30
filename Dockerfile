FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY docs ./docs
COPY evals ./evals
RUN pip install --no-cache-dir ".[pgvector]"
EXPOSE 8000
CMD ["uvicorn", "agentdesk.api.app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
