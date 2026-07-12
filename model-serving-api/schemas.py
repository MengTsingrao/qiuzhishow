# /root/AGV-main2617/model-serving-api/schemas.py
from pydantic import BaseModel, ConfigDict, Field
from typing import List, Optional, Dict, Any

class PredictionRequest(BaseModel):
    """预测请求模型"""
    observations: List[List[float]] = Field(..., description="多智能体观测值")
    agent_ids: Optional[List[int]] = Field(None, description="可选：智能体ID")
    rnn_states: Optional[List[List[float]]] = Field(None, description="可选：RNN状态")
    masks: Optional[List[float]] = Field(None, description="可选：掩码")
    available_actions: Optional[List[List[float]]] = Field(None, description="可选：可用动作")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "observations": [
                    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 智能体1的观测
                    [0.6, 0.7, 0.8, 0.9, 1.0, 0.1, 0.2, 0.3, 0.4, 0.5,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # 智能体2的观测
                ],
                "agent_ids": [0, 1],
                "masks": [1.0, 1.0],
                "rnn_states": [
                    [0.0] * 64,  # RNN状态维度
                    [0.0] * 64
                ]
            }
        }
    )

class PredictionResponse(BaseModel):
    """预测响应模型"""
    actions: List[List[float]] = Field(..., description="预测的动作")
    action_log_probs: Optional[List[float]] = Field(None, description="动作对数概率")
    rnn_states: Optional[List[List[float]]] = Field(None, description="更新后的RNN状态")
    values: Optional[List[float]] = Field(None, description="价值函数输出")
    n_agents: Optional[int] = Field(None, description="智能体数量")
    n_actions: Optional[int] = Field(None, description="动作维度")
    status: str = Field("success", description="状态")
    message: str = Field("Prediction completed", description="消息")

class TestInput(BaseModel):
    """测试用简单输入模型"""
    input_data: List[float] = Field(..., description="单个智能体的观测数据")

class Task(BaseModel):
    """任务模型"""
    shelf_id: int = Field(..., description="货架ID")
    goal_id: Optional[int] = Field(None, description="目标位置ID")

class TaskRequest(BaseModel):
    """任务请求模型"""
    tasks: List[Task] = Field(..., description="任务列表")
    max_steps: Optional[int] = Field(100, description="最大步数限制")

class TaskResponse(BaseModel):
    """任务响应模型"""
    status: str = Field(..., description="任务状态: completed/terminated")
    steps: int = Field(..., description="执行步数")
    task_shelf_id: int = Field(..., description="任务货架ID")
    goal_id: Optional[int] = Field(None, description="目标位置ID")
    assigned_agent_id: Optional[int] = Field(None, description="分配的智能体ID")
    trajectory: List[List[int]] = Field(default_factory=list, description="轨迹坐标")
    max_steps_reached: bool = Field(False, description="是否达到最大步数")
    message: str = Field("Task execution completed", description="消息")