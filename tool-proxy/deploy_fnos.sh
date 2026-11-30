#!/bin/bash
set -e

echo "=========================================================="
echo "      Feiniu NAS (fnOS) Tool-Proxy Deployment Script     "
echo "=========================================================="

APP_DIR="/vol1/1000/docker/tool-proxy"
mkdir -p "$APP_DIR"
cd "$APP_DIR"

if [ -f "/tmp/tool-proxy.tar.gz" ]; then
    echo "[1/3] Extracting /tmp/tool-proxy.tar.gz to $APP_DIR..."
    tar -zxvf /tmp/tool-proxy.tar.gz -C "$APP_DIR/"
    rm -f /tmp/tool-proxy.tar.gz
fi

DOCKER_CMD="docker"
if ! docker ps > /dev/null 2>&1; then
    DOCKER_CMD="sudo docker"
fi

echo "[2/3] Building and starting Docker container with $DOCKER_CMD..."
$DOCKER_CMD compose down || true
$DOCKER_CMD compose up -d --build

echo "[3/3] Verifying container status..."
sleep 3
$DOCKER_CMD ps | grep deepseek-tool-proxy || true

if curl -s http://127.0.0.1:5002/healthz | grep -q "ok"; then
    echo "=========================================================="
    echo "  SUCCESS: Tool Proxy is successfully running on fnOS!   "
    echo "  - Web Dashboard:     http://192.168.1.100:5002/admin    "
    echo "  - OpenAI Endpoint:   http://192.168.1.100:5002/v1       "
    echo "  - Claude Endpoint:   http://192.168.1.100:5002/v1/messages "
    echo "  - Responses API:     http://192.168.1.100:5002/v1/responses"
    echo "=========================================================="
else
    echo "Checking logs..."
    $DOCKER_CMD logs --tail 30 deepseek-tool-proxy || true
fi
