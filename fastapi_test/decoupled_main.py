"""
AGV任务调度API - 解耦版本
完全独立于AGV-main/src项目，避免路径依赖
"""

import os
import sys
import logging
import threading
import time
import json
import yaml
from copy import deepcopy
from types import SimpleNamespace as SN
from typing import Any, Dict, List, Optional

import torch as th
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# 设置项目根目录，不再依赖AGV-main路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 创建独立的模块目录结构
INDEPENDENT_MODULES_DIR = os.path.join(PROJECT_ROOT, "independent_modules")
os.makedirs(INDEPENDENT_MODULES_DIR, exist_ok=True)

app = FastAPI(
    title="AGV任务调度API(解耦版本)",
    description="完全独立于原项目的AGV自动导引车任务调度服务",
    version="3.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

class Task(BaseModel):
    """任务请求模型"""
    shelf_id: int
    goal_id: Optional[int] = None

class TaskRequest(BaseModel):
    """任务列表请求模型"""
    tasks: List[Task]
    max_steps: Optional[int] = None

class TaskResponse(BaseModel):
    """任务响应模型"""
    status: str
    steps: int
    task_shelf_id: int
    assigned_agent_id: Optional[int]
    trajectory: List[List[int]]

# ==================== 独立模块实现 ====================

class IndependentEpisodeBatch:
    """独立的批次数据管理类"""
    
    def __init__(self, scheme, groups, batch_size, max_seq_length, preprocess=None, device="cpu"):
        self.scheme = scheme
        self.groups = groups
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.preprocess = preprocess or {}
        self.device = device
        
        # 初始化数据存储
        self.data = {}
        for key in scheme:
            shape = scheme[key]["vshape"]
            if "group" in scheme[key]:
                group_size = groups[scheme[key]["group"]]
                self.data[key] = th.zeros((batch_size, max_seq_length, group_size) + shape, device=device)
            else:
                self.data[key] = th.zeros((batch_size, max_seq_length) + shape, device=device)
    
    def update(self, data_dict, ts):
        """更新指定时间步的数据"""
        for key, value in data_dict.items():
            if key in self.data:
                if isinstance(value, list):
                    value = th.tensor(value, device=self.device)
                self.data[key][:, ts] = value

class IndependentOneHot:
    """独立的OneHot编码类"""
    
    def __init__(self, out_dim):
        self.out_dim = out_dim
    
    def __call__(self, x):
        return nn.functional.one_hot(x.long(), self.out_dim).float()

class IndependentBasicController:
    """独立的基础控制器类"""
    
    def __init__(self, scheme, groups, args):
        self.scheme = scheme
        self.groups = groups
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        
        # 创建策略网络
        self.hidden_dim = getattr(args, 'hidden_dim', 64)
        self.input_dim = scheme["obs"]["vshape"][0]
        
        self.actor = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.n_actions)
        )
        
        self.hidden_states = None
        
    def init_hidden(self, batch_size=1):
        """初始化隐藏状态"""
        self.hidden_states = None
    
    def select_actions(self, batch, t_ep, t_env, test_mode=False):
        """选择动作"""
        obs = batch.data["obs"][:, t_ep]
        
        # 通过策略网络获取动作概率
        logits = self.actor(obs)
        
        if test_mode:
            # 测试模式：选择概率最高的动作
            actions = th.argmax(logits, dim=-1)
        else:
            # 训练模式：使用softmax采样
            probs = nn.functional.softmax(logits, dim=-1)
            actions = th.multinomial(probs, 1).squeeze(-1)
        
        return actions.unsqueeze(0)

class IndependentPPOLearner:
    """独立的PPO学习器"""
    
    def __init__(self, mac, scheme, logger, args):
        self.mac = mac
        self.scheme = scheme
        self.logger = logger
        self.args = args
        
        # 优化器
        self.optimizer = th.optim.Adam(mac.actor.parameters(), lr=args.lr)
        
    def cuda(self):
        """启用CUDA"""
        self.mac.actor.cuda()
    
    def load_models(self, path):
        """加载模型权重"""
        try:
            if os.path.exists(path):
                # 加载模型权重
                checkpoint = th.load(os.path.join(path, "agent.th"), map_location='cpu')
                self.mac.actor.load_state_dict(checkpoint)
                self.logger.info(f"成功加载模型权重: {path}")
        except Exception as e:
            self.logger.warning(f"加载模型权重失败: {e}")

# ==================== 环境模拟器 ====================

class IndependentEnvironment:
    """独立的环境模拟器"""
    
    def __init__(self, **kwargs):
        self.key = kwargs.get("key", "custom_env:r-bsd_hik-2agnormal-v2")
        self.time_limit = kwargs.get("time_limit", 2000)
        self.train_mode = kwargs.get("train_mode", False)
        
        # 模拟环境参数
        self.n_agents = 2
        self.n_actions = 5  # 上下左右停止
        self.episode_limit = 2000
        
        # 地图信息
        self.map_width = 20
        self.map_height = 60
        self.goals = [(7, 55), (13, 54), (16, 54)]
        
        # 智能体状态
        self.agents = [
            {"pos": [3, 51], "shelf": None, "goal": None, "path": []},
            {"pos": [5, 51], "shelf": None, "goal": None, "path": []}
        ]
        
        self.agent_shelf_map = {}
        self.external_tasks = []
        
        # 路径规划计数器
        self.step_count = 0
        self.success_flags = [False, False]
    
    def get_env_info(self):
        """获取环境信息"""
        return {
            "n_agents": self.n_agents,
            "n_actions": self.n_actions,
            "episode_limit": self.episode_limit,
            "state_shape": (self.n_agents * 4,),  # 每个智能体的位置和目标信息
            "obs_shape": (10,)  # 简化的观测空间
        }
    
    def reset(self):
        """重置环境"""
        self.agents = [
            {"pos": [3, 51], "shelf": None, "goal": None, "path": []},
            {"pos": [5, 51], "shelf": None, "goal": None, "path": []}
        ]
        self.agent_shelf_map = {}
        self.step_count = 0
        self.success_flags = [False, False]
        return self.get_state()
    
    def get_state(self):
        """获取全局状态"""
        state = []
        for agent in self.agents:
            state.extend(agent["pos"])
            if agent["goal"]:
                state.extend(agent["goal"])
            else:
                state.extend([0, 0])
        return th.tensor(state, dtype=th.float32)
    
    def get_obs(self):
        """获取观测"""
        obs = []
        for i, agent in enumerate(self.agents):
            # 简化的观测：当前位置和最近目标
            obs.append([agent["pos"][0], agent["pos"][1], 
                       agent["goal"][0] if agent["goal"] else 0,
                       agent["goal"][1] if agent["goal"] else 0,
                       i, 0, 0, 0, 0, 0])  # 填充到10维
        return [obs]
    
    def get_avail_actions(self):
        """获取可用动作"""
        # 所有动作都可用
        return [[1, 1, 1, 1, 1] for _ in range(self.n_agents)]
    
    def add_external_tasks(self, tasks):
        """添加外部任务"""
        self.external_tasks = tasks
    
    def assign_task(self):
        """分配任务"""
        if not self.external_tasks:
            return
        
        # 简单的任务分配逻辑
        for i, (shelf_id, goal_id) in enumerate(self.external_tasks):
            if i < self.n_agents:
                agent_id = i + 1
                goal = self.goals[goal_id - 1] if goal_id else self.goals[0]
                
                self.agents[i]["shelf"] = shelf_id
                self.agents[i]["goal"] = goal
                self.agent_shelf_map[agent_id] = (shelf_id, goal_id)
                
                # 简单的路径规划
                self._plan_path(i)
    
    def _plan_path(self, agent_idx):
        """简单的路径规划"""
        agent = self.agents[agent_idx]
        if not agent["goal"]:
            return
        
        # 简单的直线路径规划
        start_x, start_y = agent["pos"]
        goal_x, goal_y = agent["goal"]
        
        path = []
        x, y = start_x, start_y
        
        while x != goal_x or y != goal_y:
            if x < goal_x:
                x += 1
            elif x > goal_x:
                x -= 1
            elif y < goal_y:
                y += 1
            elif y > goal_y:
                y -= 1
            path.append([x, y])
        
        agent["path"] = path
    
    def step(self, actions):
        """执行一步动作"""
        rewards = [0.0] * self.n_agents
        
        for i, action in enumerate(actions):
            agent = self.agents[i]
            
            # 根据动作更新位置
            if action == 0:  # 上
                agent["pos"][1] = min(agent["pos"][1] + 1, self.map_height - 1)
            elif action == 1:  # 下
                agent["pos"][1] = max(agent["pos"][1] - 1, 0)
            elif action == 2:  # 左
                agent["pos"][0] = max(agent["pos"][0] - 1, 0)
            elif action == 3:  # 右
                agent["pos"][0] = min(agent["pos"][0] + 1, self.map_width - 1)
            # action == 4: 停止
            
            # 检查是否到达目标
            if agent["goal"] and agent["pos"] == agent["goal"]:
                rewards[i] = 1.0
                self.success_flags[i] = True
                agent["goal"] = None
        
        self.step_count += 1
        
        # 获取智能体位置用于轨迹记录
        agent_points = [agent["pos"] for agent in self.agents]
        
        done = self.step_count >= self.time_limit or all(self.success_flags)
        
        return None, rewards, done, False, {
            "agent_points": agent_points,
            "success_flag_two": self.success_flags
        }

# ==================== 解耦服务类 ====================

class DecoupledModelService:
    """解耦的模型服务类"""
    
    def __init__(self):
        self._init_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self.initialized = False
        self.args: Optional[SN] = None
        self.env = None
        self.mac = None
        self.learner = None
        self.new_batch = None
        self.t_env = 0
        self.env_ready = False
        self.logger = logging.getLogger("agv_decoupled_service")
        self._setup_logger()
        
        # 配置管理
        self.config_dir = os.path.join(PROJECT_ROOT, "config")
        os.makedirs(self.config_dir, exist_ok=True)
        
    def _setup_logger(self):
        """设置日志记录器"""
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "[%(levelname)s %(asctime)s] %(name)s %(message)s",
                "%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def _create_default_config(self):
        """创建默认配置"""
        config = {
            "runner": "episode",
            "mac": "basic_mac",
            "env": "gymma",
            "common_reward": True,
            "reward_scalarisation": "sum",
            "env_args": {
                "key": "custom_env:r-bsd_hik-2agnormal-v2",
                "time_limit": 2000,
                "train_mode": False
            },
            "batch_size_run": 1,
            "use_cuda": th.cuda.is_available(),
            "lr": 0.0005,
            "hidden_dim": 128,
            "learner": "ppo_learner",
            "checkpoint_path": os.path.join(PROJECT_ROOT, "models", "mappo_model"),
            "seed": 991486068
        }
        
        # 保存配置
        config_path = os.path.join(self.config_dir, "default.yaml")
        with open(config_path, "w") as f:
            yaml.dump(config, f)
        
        return config
    
    def _build_system(self):
        """构建系统组件"""
        try:
            self.logger.info("开始构建解耦系统组件...")
            
            # 加载配置
            config = self._create_default_config()
            self.args = SN(**config)
            self.args.device = "cuda" if self.args.use_cuda else "cpu"
            self.args.n_agents = 2
            self.args.n_actions = 5
            
            self.logger.info(f"使用设备: {self.args.device}")
            
            # 构建环境
            self.logger.info("构建独立环境中...")
            self.env = IndependentEnvironment(**self.args.env_args)
            
            # 获取环境信息
            env_info = self.env.get_env_info()
            self.args.n_agents = env_info["n_agents"]
            self.args.n_actions = env_info["n_actions"]
            self.args.state_shape = env_info["state_shape"]
            
            # 获取目标点信息
            self.n_goals = len(self.env.goals)
            self.logger.info(f"环境信息: 智能体数量={self.args.n_agents}, 动作数量={self.args.n_actions}, 目标点数量={self.n_goals}")
            
            # 构建数据模式
            scheme = {
                "state": {"vshape": env_info["state_shape"]},
                "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
                "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
                "avail_actions": {
                    "vshape": (env_info["n_actions"],),
                    "group": "agents",
                    "dtype": th.int,
                },
                "terminated": {"vshape": (1,), "dtype": th.uint8},
                "reward": {"vshape": (1,)}
            }
            
            groups = {"agents": self.args.n_agents}
            preprocess = {"actions": ("actions_onehot", [IndependentOneHot(out_dim=self.args.n_actions)])}
            
            # 创建批次函数
            self.new_batch = lambda: IndependentEpisodeBatch(
                scheme,
                groups,
                self.args.batch_size_run,
                env_info["episode_limit"] + 1,
                preprocess=preprocess,
                device=self.args.device,
            )
            
            # 构建控制器和学习器
            self.logger.info("构建独立控制器和学习器中...")
            self.mac = IndependentBasicController(scheme, groups, self.args)
            self.learner = IndependentPPOLearner(self.mac, scheme, self.logger, self.args)
            
            if self.args.use_cuda:
                self.learner.cuda()
            
            # 尝试加载模型权重
            model_dir = os.path.join(PROJECT_ROOT, "models")
            os.makedirs(model_dir, exist_ok=True)
            
            # 检查是否有可用的模型文件
            if os.path.exists(self.args.checkpoint_path):
                self.learner.load_models(self.args.checkpoint_path)
            else:
                self.logger.warning("未找到模型文件，将使用随机初始化的权重")
            
            self.initialized = True
            self.env_ready = False
            self.logger.info("解耦系统组件构建完成")
            
        except Exception as e:
            self.logger.error(f"构建解耦系统组件失败: {e}")
            raise
    
    def ensure_initialized(self):
        """确保系统已初始化"""
        if self.initialized:
            return
        with self._init_lock:
            if not self.initialized:
                self._build_system()
    
    def _ensure_env_ready(self):
        """确保环境已准备好"""
        if self.env_ready:
            return
        self.env.reset()
        self.env_ready = True
    
    def predict(self, shelf_id: int, goal_id: int, max_steps: Optional[int] = None) -> Dict[str, Any]:
        """使用解耦模型进行预测"""
        self.ensure_initialized()
        
        # 验证 goal_id 范围
        if goal_id is not None:
            if not (1 <= goal_id <= self.n_goals):
                raise ValueError(f"goal_id {goal_id} 超出有效范围 [1, {self.n_goals}]")
        
        with self._run_lock:
            self._ensure_env_ready()
            
            self.logger.info(f"开始执行任务: 货架={shelf_id}, 目标点={goal_id}")
            
            # 添加外部任务
            self.env.add_external_tasks([(shelf_id, goal_id)])
            self.env.assign_task()
            
            # 确定哪个智能体被分配了任务
            assigned_agent_id: Optional[int] = None
            for agent_id, (sid, _gid) in self.env.agent_shelf_map.items():
                if sid == shelf_id:
                    assigned_agent_id = agent_id
                    break
            
            # 准备批次数据
            batch = self.new_batch()
            t = 0
            self.mac.init_hidden(batch_size=self.args.batch_size_run)
            trajectory: List[List[int]] = []
            
            terminated = False
            tasks_done = False
            
            self.logger.info(f"开始执行任务: 货架{shelf_id} -> 工作站{goal_id}, 分配AGV: {assigned_agent_id}")
            
            # 主循环
            while not terminated:
                # 准备状态数据
                pre_transition_data = {
                    "state": [self.env.get_state()],
                    "avail_actions": [self.env.get_avail_actions()],
                    "obs": [self.env.get_obs()],
                }
                batch.update(pre_transition_data, ts=t)
                
                # 选择动作
                actions = self.mac.select_actions(batch, t_ep=t, t_env=self.t_env, test_mode=True)
                
                # 执行动作
                _, reward, done, truncated, env_info = self.env.step(actions[0])
                done = done or truncated
                
                # 记录轨迹
                if "agent_points" in env_info:
                    points = env_info["agent_points"]
                    if len(points) == self.args.n_agents and assigned_agent_id:
                        idx = assigned_agent_id - 1
                        x, y = int(points[idx][0]), int(points[idx][1])
                        trajectory.append([x, y])
                
                # 检查任务是否完成
                tasks_done = False
                if assigned_agent_id and "success_flag_two" in env_info:
                    flags = env_info["success_flag_two"]
                    if len(flags) >= assigned_agent_id and flags[assigned_agent_id - 1]:
                        tasks_done = True
                
                terminated = done or tasks_done
                if max_steps is not None and t >= max_steps:
                    terminated = True
                
                # 准备后续数据
                post_transition_data = {
                    "actions": actions,
                    "terminated": [(done,)],
                    "reward": [(reward,)]
                }
                batch.update(post_transition_data, ts=t)
                
                t += 1
                
                if done:
                    self.env_ready = False
                    break
            
            # 准备最后的数据
            last_data = {
                "state": [self.env.get_state()],
                "avail_actions": [self.env.get_avail_actions()],
                "obs": [self.env.get_obs()],
            }
            batch.update(last_data, ts=t)
            
            self.t_env += t
            
            # 确定状态
            status = "completed" if tasks_done else "terminated"
            
            self.logger.info(f"任务完成: 状态={status}, 步数={t}, 分配AGV={assigned_agent_id}")
            
            return {
                "status": status,
                "steps": t,
                "task_shelf_id": shelf_id,
                "assigned_agent_id": assigned_agent_id,
                "trajectory": trajectory,
            }

# ==================== API端点 ====================

# 创建解耦服务实例
decoupled_service = DecoupledModelService()

@app.get("/")
async def root():
    """根路径，返回API信息"""
    return {
        "message": "AGV任务调度API(解耦版本)",
        "version": "3.0.0",
        "docs": "/docs",
        "model_type": "独立MAPPO",
        "status": "initialized" if decoupled_service.initialized else "initializing"
    }

@app.post("/api/task", response_model=TaskResponse)
async def process_task(request: TaskRequest):
    """处理AGV任务请求（解耦版本）"""
    
    # 检查任务数量
    if len(request.tasks) == 0:
        raise HTTPException(status_code=400, detail="任务列表不能为空")
    
    if len(request.tasks) > 1:
        raise HTTPException(status_code=400, detail="每次请求只支持一个任务")
    
    # 获取第一个任务
    task = request.tasks[0]
    
    # 确保服务已初始化，以获取 n_goals
    decoupled_service.ensure_initialized()
    
    # 验证 goal_id 范围
    if task.goal_id is not None:
        max_goals = decoupled_service.n_goals
        if not (1 <= task.goal_id <= max_goals):
            raise HTTPException(
                status_code=400, 
                detail=f"goal_id {task.goal_id} 超出有效范围 [1, {max_goals}]"
            )
    
    try:
        # 调用解耦模型进行预测
        result = decoupled_service.predict(task.shelf_id, task.goal_id, request.max_steps)
        
        return TaskResponse(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        decoupled_service.logger.exception("任务执行失败")
        raise HTTPException(status_code=500, detail=f"任务处理失败: {str(e)}")

@app.get("/api/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy" if decoupled_service.initialized else "initializing",
        "service": "AGV任务调度API(解耦版本)",
        "model_initialized": decoupled_service.initialized,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

@app.get("/api/model/info")
async def model_info():
    """获取模型信息"""
    if not decoupled_service.initialized:
        return {
            "model_type": "独立MAPPO",
            "status": "initializing",
            "description": "完全解耦的AGV路径规划模型"
        }
    
    return {
        "model_type": "独立MAPPO",
        "version": "3.0.0",
        "description": "完全解耦的AGV路径规划模型",
        "supported_tasks": ["agv_path_planning"],
        "n_agents": getattr(decoupled_service.args, 'n_agents', 'unknown'),
        "n_actions": getattr(decoupled_service.args, 'n_actions', 'unknown'),
        "n_goals": decoupled_service.n_goals,
        "device": getattr(decoupled_service.args, 'device', 'unknown'),
        "architecture": "完全独立，不依赖AGV-main/src"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)