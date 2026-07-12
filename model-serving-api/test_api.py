# /root/AGV-main2617/model-serving-api/test_api.py
import requests
import json
import time

# API基础URL
BASE_URL = "http://localhost:8000"

def test_health():
    """测试健康检查"""
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_model_info():
    """测试模型信息"""
    response = requests.get(f"{BASE_URL}/model/info")
    print("Model Info:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_checkpoints():
    """测试检查点列表"""
    response = requests.get(f"{BASE_URL}/checkpoints")
    print("Checkpoints:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_predict():
    """测试预测"""
    # 获取模型信息以确定观测维度
    model_info = requests.get(f"{BASE_URL}/model/info").json()
    n_agents = model_info["model_info"].get("n_agents", 2)
    
    # 创建测试数据（假设观测维度为37）
    obs_dim = 37
    observations = []
    for i in range(n_agents):
        obs = [float(i * 0.1 + j * 0.01) for j in range(obs_dim)]
        observations.append(obs)
    
    payload = {
        "observations": observations,
        "agent_ids": list(range(n_agents)),
        "masks": [1.0] * n_agents,
        "rnn_states": [[0.0] * 64 for _ in range(n_agents)]
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=payload)
    print("Predict Response:")
    print(json.dumps(response.json(), indent=2))
    print()
    
    return response.json()

def test_task_simulation():
    """测试任务模拟"""
    payload = {
        "tasks": [
            {
                "shelf_id": 1,
                "goal_id": 1
            }
        ],
        "max_steps": 50
    }
    
    response = requests.post(f"{BASE_URL}/task/simulate", json=payload)
    print("Task Simulation Response:")
    print(json.dumps(response.json(), indent=2))
    print()
    
    return response.json()

def test_batch_predict():
    """测试批量预测"""
    model_info = requests.get(f"{BASE_URL}/model/info").json()
    n_agents = model_info["model_info"].get("n_agents", 2)
    obs_dim = 37
    
    requests_list = []
    for batch_i in range(3):
        observations = []
        for agent_i in range(n_agents):
            obs = [float(batch_i * 0.3 + agent_i * 0.1 + j * 0.01) for j in range(obs_dim)]
            observations.append(obs)
        
        requests_list.append({
            "observations": observations,
            "agent_ids": list(range(n_agents)),
            "masks": [1.0] * n_agents
        })
    
    response = requests.post(f"{BASE_URL}/predict/batch", json=requests_list)
    print("Batch Predict Response:")
    print(json.dumps(response.json(), indent=2))
    print()

if __name__ == "__main__":
    print("Testing MAPPO Model Serving API")
    print("=" * 50)
    
    # 等待服务启动
    time.sleep(2)
    
    try:
        # 测试健康检查
        test_health()
        
        # 测试模型信息
        test_model_info()
        
        # 测试检查点
        test_checkpoints()
        
        # 测试预测
        test_predict()
        
        # 测试任务模拟
        test_task_simulation()
        
        # 测试批量预测
        test_batch_predict()
        
        print("All tests completed successfully!")
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()