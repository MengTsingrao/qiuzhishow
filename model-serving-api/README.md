model-serving-api/
├── app.py                  # FastAPI主应用
├── models/
│   └── model_loader.py     # 模型加载器
├── schemas.py              # 请求/响应模型
├── requirements.txt         # 依赖
├── Dockerfile              # Docker配置
├── .env.example            # 环境变量示例
└── README.md               # 说明文档

<!-- # MAPPO模型服务API

用于加载和调用MAPPO强化学习模型的FastAPI服务。

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt

# 开发模式
uvicorn app:app --reload --host 0.0.0.0 --port 8000

# 生产模式
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4

# 构建镜像
docker build -t mappo-api .

# 运行容器
docker run -d -p 8000:8000 \
  -v /root/AGV-main2617/AGV-main/results/models:/models \
  --name mappo-api \
  mappo-api

  chmod +x start.sh

  ./start.sh

  # 在另一个终端测试
curl http://localhost:8000/health
curl http://localhost:8000/checkpoints
curl http://localhost:8000/test/simple -->



# 确保在正确的目录(成功)
cd ~/AGV-main2617/model-serving-api

# 激活环境
conda activate pytorch-rl

# 启动服务
python app.py

uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# 检查API是否运行
curl http://localhost:8000/

# 测试健康检查
curl http://localhost:8000/health

# 测试简单预测
curl -X POST http://localhost:8000/test/predict \
  -H "Content-Type: application/json" \
  -d '{"input_data": [0.1, 0.2, 0.3, 0.4, 0.5]}'

# 测试完整预测
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "observations": [
      [0.1, 0.2, 0.3, 0.4, 0.5],
      [0.6, 0.7, 0.8, 0.9, 1.0]
    ]
  }'


  # 测试完整预测端点（支持多智能体）
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "observations": [
      [0.1, 0.2, 0.3, 0.4, 0.5],
      [0.6, 0.7, 0.8, 0.9, 1.0],
      [0.2, 0.3, 0.4, 0.5, 0.6]
    ],
    "agent_ids": [0, 1, 2],
    "masks": [1.0, 1.0, 1.0],
    "rnn_states": [
      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ]
  }'


  cd /root/AGV-main2617/model-serving-api
python app.py
# 或者
uvicorn app:app --host 0.0.0.0 --port 8000


# 运行测试脚本
python test_api.py

# 或者使用curl测试
curl http://localhost:8000/health
curl http://localhost:8000/model/info

# 测试预测
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "observations": [
      [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.6, 0.7, 0.8, 0.9, 1.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ],
    "agent_ids": [0, 1],
    "masks": [1.0, 1.0]
  }'