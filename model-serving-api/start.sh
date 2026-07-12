#!/bin/bash

# 启动MAPPO模型服务API

echo "Starting MAPPO Model Serving API..."
echo "======================================"

# 设置模型路径（处理空格）
MODEL_PATH="/root/AGV-main2617/AGV-main/results/models/mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09 22:16:59.099888"

echo "Model path: $MODEL_PATH"
echo ""

# 检查模型路径是否存在
if [ -d "$MODEL_PATH" ]; then
    echo "✓ Model directory exists"
    echo "Contents:"
    ls -la "$MODEL_PATH"
else
    echo "✗ Model directory not found: $MODEL_PATH"
    echo "Please check the path and try again."
    exit 1
fi

echo ""
echo "Starting FastAPI server..."
echo "API will be available at: http://localhost:8000"
echo "API docs: http://localhost:8000/docs"
echo "Press Ctrl+C to stop"
echo ""

# 启动服务
uvicorn app:app --host 0.0.0.0 --port 8000 --reload