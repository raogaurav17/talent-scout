FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY talent_scout ./talent_scout
COPY app.py ./
RUN useradd -m scout && chown -R scout /app
USER scout
EXPOSE 8501
# Secrets are injected at runtime (-e / --env-file); nothing is baked into the image.
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
