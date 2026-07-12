# /root/AGV-main2617/model-serving-api/app.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
import time
import os
import sys
from typing import Dict, Any, List, Optional

# 添加 AGV-main/src 到路径，让 components 等模块可导入
sys.path.insert(0, '/root/AGV-main2617/AGV-main/src')

# 导入模型加载器
from models.model_loader import ModelLoader
from schemas import PredictionRequest, PredictionResponse, TestInput, TaskRequest, TaskResponse

# 全局模型加载器
model_loader = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global model_loader
    
    # 启动时加载模型
    model_path = os.getenv("MODEL_PATH", 
                          "/root/AGV-main2617/AGV-main/results/models/mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09 22:16:59.099888")
    device = os.getenv("TORCH_DEVICE", "cpu")
    
    try:
        print(f"Loading model from {model_path}...")
        print(f"Using device: {device}")
        
        # 初始化模型加载器（会在初始化时自动加载模型）
        model_loader = ModelLoader(model_path=model_path, device=device)
        
        # 可以加载特定检查点（可选）
        # model_loader.load_checkpoint(20405000)
        
        print("Model loaded successfully")
        
        # 打印模型信息
        model_info = model_loader.get_model_info()
        print(f"Model info: {model_info}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
        model_loader = None
    
    yield
    
    # 关闭时清理资源
    if model_loader:
        print("Cleaning up model resources...")
        # 这里可以添加清理逻辑

app = FastAPI(
    title="MAPPO Model Serving API",
    description="API for serving MAPPO multi-agent reinforcement learning model",
    version="2.0.0",
    lifespan=lifespan
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """根端点"""
    model_info = model_loader.get_model_info() if model_loader else {}
    
    return {
        "message": "MAPPO Model Serving API",
        "version": "2.0.0",
        "model_loaded": model_loader is not None,
        "model_info": model_info,
        "endpoints": [
            {"path": "/", "method": "GET", "description": "API信息"},
            {"path": "/health", "method": "GET", "description": "健康检查"},
            {"path": "/model/info", "method": "GET", "description": "获取模型信息"},
            {"path": "/checkpoints", "method": "GET", "description": "获取检查点信息"},
            {"path": "/predict", "method": "POST", "description": "模型预测"},
            {"path": "/predict/batch", "method": "POST", "description": "批量预测"},
            {"path": "/task/simulate", "method": "POST", "description": "任务模拟"},
            {"path": "/test/simple", "method": "GET", "description": "简单测试"},
            {"path": "/test/predict", "method": "POST", "description": "测试预测"},
            {"path": "/switch_checkpoint/{checkpoint_step}", "method": "POST", "description": "切换检查点"}
        ]
    }

@app.get("/health")
async def health_check():
    """健康检查端点"""
    if model_loader is None:
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "message": "Model not loaded"
        }
    
    try:
        # 尝试获取模型信息来验证模型是否正常工作
        model_info = model_loader.get_model_info()
        
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_path": model_info.get("model_path"),
            "device": model_info.get("device"),
            "n_agents": model_info.get("n_agents"),
            "n_actions": model_info.get("n_actions"),
            "current_checkpoint": model_info.get("current_checkpoint"),
            "timestamp": time.time()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "model_loaded": True,
            "error": str(e),
            "timestamp": time.time()
        }

@app.get("/model/info")
async def get_model_info():
    """获取详细的模型信息"""
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        model_info = model_loader.get_model_info()
        return {
            "status": "success",
            "model_info": model_info,
            "timestamp": time.time()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")

@app.get("/checkpoints")
async def get_checkpoints():
    """获取检查点信息"""
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    model_path = model_loader.model_path
    
    try:
        # 扫描检查点目录
        checkpoints = []
        if os.path.exists(model_path):
            for item in os.listdir(model_path):
                item_path = os.path.join(model_path, item)
                if os.path.isdir(item_path) and item.isdigit():
                    checkpoints.append({
                        "step": int(item),
                        "path": item_path,
                        "size": sum(os.path.getsize(os.path.join(item_path, f)) 
                                   for f in os.listdir(item_path) 
                                   if os.path.isfile(os.path.join(item_path, f)))
                    })
        
        # 按步数排序
        checkpoints.sort(key=lambda x: x["step"])
        
        return {
            "model_path": model_path,
            "checkpoints": checkpoints,
            "total": len(checkpoints),
            "latest": checkpoints[-1]["step"] if checkpoints else None,
            "timestamp": time.time()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get checkpoints: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    单次预测端点
    接收观测数据，返回模型预测的动作
    """
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # 验证输入数据
        if not request.observations:
            raise HTTPException(status_code=400, detail="Observations cannot be empty")
        
        # 获取模型信息以验证输入维度
        model_info = model_loader.get_model_info()
        n_agents = model_info.get("n_agents")
        
        if n_agents and len(request.observations) != n_agents:
            raise HTTPException(
                status_code=400, 
                detail=f"Expected {n_agents} agents, got {len(request.observations)}"
            )
        
        # 执行预测
        result = model_loader.predict(
            observations=request.observations,
            rnn_states=request.rnn_states,
            masks=request.masks,
            available_actions=request.available_actions
        )
        
        return PredictionResponse(
            actions=result["actions"],
            action_log_probs=result.get("action_log_probs"),
            rnn_states=result.get("rnn_states"),
            values=result.get("values"),
            status="success",
            message="Prediction completed successfully"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(requests: List[PredictionRequest]):
    """
    批量预测端点
    接收多个预测请求，批量处理
    """
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    results = []
    for i, request in enumerate(requests):
        try:
            result = model_loader.predict(
                observations=request.observations,
                rnn_states=request.rnn_states,
                masks=request.masks,
                available_actions=request.available_actions
            )
            
            results.append({
                "request_id": i,
                "actions": result["actions"],
                "action_log_probs": result.get("action_log_probs"),
                "rnn_states": result.get("rnn_states"),
                "values": result.get("values"),
                "status": "success",
                "timestamp": time.time()
            })
            
        except Exception as e:
            results.append({
                "request_id": i,
                "status": "error",
                "error": str(e),
                "timestamp": time.time()
            })
    
    return {
        "batch_results": results,
        "total": len(results),
        "successful": sum(1 for r in results if r["status"] == "success"),
        "failed": sum(1 for r in results if r["status"] == "error"),
        "timestamp": time.time()
    }

@app.post("/task/simulate")
async def simulate_task(task_request: TaskRequest):
    """
    任务模拟端点
    运行完整的任务模拟
    """
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        if not task_request.tasks:
            raise HTTPException(status_code=400, detail="No tasks provided")
        
        # 目前只支持单个任务
        if len(task_request.tasks) != 1:
            raise HTTPException(status_code=400, detail="Only one task per request is allowed")
        
        task = task_request.tasks[0]
        
        # 运行任务模拟
        result = model_loader.run_task_simulation(
            shelf_id=task.shelf_id,
            goal_id=task.goal_id,
            max_steps=task_request.max_steps or 100
        )
        
        return TaskResponse(
            status=result["status"],
            steps=result["steps"],
            task_shelf_id=result["task_shelf_id"],
            goal_id=result.get("goal_id"),
            assigned_agent_id=result.get("assigned_agent_id"),
            trajectory=result.get("trajectory", []),
            max_steps_reached=result.get("max_steps_reached", False),
            message="Task simulation completed"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Task simulation error: {str(e)}")

@app.get("/test/simple")
async def test_simple():
    """简单测试端点"""
    if model_loader is None:
        return {
            "status": "error",
            "message": "Model not loaded",
            "timestamp": time.time()
        }
    
    try:
        # 获取模型信息
        model_info = model_loader.get_model_info()
        
        # 创建简单的测试观测
        n_agents = model_info.get("n_agents", 2)
        obs_dim = 37  # 假设观测维度为37，根据实际环境调整
        
        # 生成测试观测
        test_observations = [[0.0] * obs_dim for _ in range(n_agents)]
        
        return {
            "status": "ok",
            "message": "API and model are running",
            "model_loaded": True,
            "n_agents": n_agents,
            "obs_dim": obs_dim,
            "test_observations_available": True,
            "timestamp": time.time()
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Test failed: {str(e)}",
            "timestamp": time.time()
        }

@app.post("/test/predict")
async def test_predict(input_data: TestInput):
    """测试预测端点（简化版）"""
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # 获取模型信息
        model_info = model_loader.get_model_info()
        n_agents = model_info.get("n_agents", 2)
        obs_dim = 37  # 根据实际环境调整
        
        # 检查输入维度
        if len(input_data.input_data) != obs_dim:
            raise HTTPException(
                status_code=400, 
                detail=f"Expected observation dimension {obs_dim}, got {len(input_data.input_data)}"
            )
        
        # 为所有智能体复制相同的观测
        observations = [input_data.input_data] * n_agents
        
        # 执行预测
        result = model_loader.predict(observations=observations)
        
        return {
            "status": "success",
            "input_dim": len(input_data.input_data),
            "n_agents": n_agents,
            "predicted_actions": result["actions"],
            "action_log_probs": result.get("action_log_probs"),
            "values": result.get("values"),
            "message": "Test prediction completed"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Test prediction failed: {str(e)}")

@app.post("/switch_checkpoint/{checkpoint_step}")
async def switch_checkpoint(checkpoint_step: int):
    """切换模型检查点"""
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # 调用模型加载器的切换检查点方法
        model_loader.load_checkpoint(checkpoint_step)
        
        return {
            "status": "success",
            "message": f"Switched to checkpoint {checkpoint_step}",
            "current_checkpoint": checkpoint_step,
            "timestamp": time.time()
        }
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to switch checkpoint: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )