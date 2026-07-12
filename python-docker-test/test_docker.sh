#!/bin/bash

# Docker 测试脚本
set -e

echo "=== Python Docker 测试 ==="

# 构建镜像
echo "1. 构建 Docker 镜像..."
docker build -t python-docker-test .

echo "2. 运行容器测试..."
echo "   2.1 测试基本运行..."
docker run --rm python-docker-test python --version

echo "   2.2 测试应用..."
CONTAINER_ID=$(docker run -d -p 5000:5000 python-docker-test)
sleep 5  # 等待应用启动

echo "   2.3 测试健康检查..."
curl -f http://localhost:5000/health || (echo "健康检查失败!" && exit 1)

echo "   2.4 测试系统信息端点..."
curl http://localhost:5000/info | python -m json.tool

echo "   2.5 测试问候端点..."
curl http://localhost:5000/hello/Docker | python -m json.tool

echo "   2.6 清理容器..."
docker stop $CONTAINER_ID

echo "=== 测试完成 ==="