FROM python:3.11-slim

WORKDIR /app

# Install python dependencies via fast Tsinghua PyPI mirror
COPY requirements.txt .
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# Copy application files
COPY *.py ./
COPY static/ ./static/
COPY config.json ./

EXPOSE 5002

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5002/healthz')" || exit 1

CMD ["python", "main.py"]
