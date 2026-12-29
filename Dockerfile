FROM python:3.13-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY data data
COPY eval eval
ENV MODEL_CACHE_DIR=/models
RUN useradd --create-home graphrag && mkdir /models && chown graphrag /models
USER graphrag
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
