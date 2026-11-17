FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY jarvis ./jarvis
RUN pip install --no-cache-dir .
ENV JARVIS_WORKSPACE=/data/workspace
EXPOSE 8000
CMD ["uvicorn", "jarvis.server:app", "--host", "0.0.0.0", "--port", "8000"]
