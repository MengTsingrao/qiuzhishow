"""
AGV任务调度API - 真实模型版本
集成原项目中的MAPPO模型进行实际的预测
"""

import os
import sys
import logging
import threading
import time
from copy import deepcopy
from types import SimpleNamespace as SN
from typing import Any, Dict, List, Optional

# 添加原项目路径到sys.path，确保可以导入原项目的模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGV_SRC_PATH = os.path.join(PROJECT_ROOT, "AGV-main", "src")

if AGV_SRC_PATH not in sys.path:
    sys.path.insert(0, AGV_SRC_PATH)

import torch as th
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# 导入原项目的必要组件
try:
    from components.episode_buffer import EpisodeBatch
    from components.transforms import OneHot
    from controllers import REGISTRY as mac_REGISTRY
    from envs import REGISTRY as env_REGISTRY
    from learners import REGISTRY as le_REGISTRY
    from run import args_sanity_check
except ImportError as e:
    print(f"导入原项目模块失败: {e}")
    print(f"请确保AGV-main/src目录存在且包含必要的模块")
    sys.exit(1)

app = FastAPI(
    title="AGV任务调度API(真实模型)",
    description="基于MAPPO模型的AGV自动导引车任务调度服务",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

class Task(BaseModel):
    """任务请求模型"""
    shelf_id: int
    goal_id: Optional[int] = None
    
    def validate_goal_id(self, max_goals: int):
        """验证goal_id是否在有效范围内"""
        if self.goal_id is not None:
            if not (1 <= self.goal_id <= max_goals):
                raise ValueError(f"goal_id必须在1到{max_goals}之间，当前值: {self.goal_id}")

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

class RealModelService:
    """真实模型服务类，集成原项目的MAPPO模型"""
    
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
        self.logger = logging.getLogger("agv_real_service")
        self._setup_logger()
        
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
    
    def _recursive_update(self, base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
        """递归更新配置字典"""
        for k, v in updates.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k] = self._recursive_update(base[k], v)
            else:
                base[k] = v
        return base
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            # 配置文件路径
            default_path = os.path.join(AGV_SRC_PATH, "config", "default.yaml")
            env_path = os.path.join(AGV_SRC_PATH, "config", "envs", "gymma.yaml")
            alg_path = os.path.join(AGV_SRC_PATH, "config", "algs", "mappo.yaml")
            
            self.logger.info(f"加载配置文件: {default_path}")
            
            # 加载基础配置
            with open(default_path, "r") as f:
                config_dict = yaml.load(f, Loader=yaml.FullLoader)
            
            # 加载环境配置
            if os.path.exists(env_path):
                with open(env_path, "r") as f:
                    env_config = yaml.load(f, Loader=yaml.FullLoader)
                config_dict = self._recursive_update(config_dict, env_config)
            
            # 加载算法配置
            if os.path.exists(alg_path):
                with open(alg_path, "r") as f:
                    alg_config = yaml.load(f, Loader=yaml.FullLoader)
                config_dict = self._recursive_update(config_dict, alg_config)
            
            # 服务特定的覆盖配置
            config_dict["runner"] = "episode"
            config_dict["batch_size_run"] = 1
            config_dict["render"] = False
            config_dict["evaluate"] = True
            config_dict["test_nepisode"] = 1
            config_dict["env_args"]["time_limit"] = 2000
            config_dict["env_args"]["key"] = "custom_env:r-bsd_hik-2agnormal-v2"
            config_dict["env_args"]["train_mode"] = False
            
            # 模型路径 - 请根据实际情况修改
            checkpoint_path = os.path.join(PROJECT_ROOT, "AGV-main", "results", "models", 
                                         "mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09 22:16:59.099888")
            config_dict["checkpoint_path"] = checkpoint_path
            
            # 设置随机种子
            config_dict["seed"] = 991486068
            config_dict["env_args"]["seed"] = config_dict["seed"]
            
            self.logger.info("配置文件加载完成")
            return config_dict
            
        except Exception as e:
            self.logger.error(f"加载配置文件失败: {e}")
            raise
    
    def _build_system(self):
        """构建系统组件（环境、控制器、学习器）"""
        try:
            self.logger.info("开始构建系统组件...")
            
            # 加载并检查配置
            config_dict = self._load_config()
            config_dict = args_sanity_check(config_dict, self.logger)
            self.args = SN(**config_dict)
            self.args.device = "cuda" if self.args.use_cuda else "cpu"
            
            self.logger.info(f"使用设备: {self.args.device}")
            
            # 构建环境
            self.logger.info("构建环境中...")
            self.env = env_REGISTRY[self.args.env](
                **self.args.env_args,
                common_reward=self.args.common_reward,
                reward_scalarisation=self.args.reward_scalarisation,
            )
            
            # 设置环境最大步数
            try:
                self.env.unwrapped.max_steps = 2000
                if hasattr(self.env, "_env") and hasattr(self.env._env, "_max_episode_steps"):
                    self.env._env._max_episode_steps = 2000
            except Exception:
                pass
            
            # 获取环境信息
            env_info = self.env.get_env_info()
            self.args.n_agents = env_info["n_agents"]
            self.args.n_actions = env_info["n_actions"]
            self.args.state_shape = env_info["state_shape"]
            
            # 获取目标点信息
            self.n_goals = len(self.env.goals) if hasattr(self.env, 'goals') else 3
            self.logger.info(f"环境信息: 智能体数量={self.args.n_agents}, 动作数量={self.args.n_actions}, 目标点数量={self.n_goals}")
            self.logger.info(f"目标点坐标: {getattr(self.env, 'goals', '未知')}")
            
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
            }
            
            if self.args.common_reward:
                scheme["reward"] = {"vshape": (1,)}
            else:
                scheme["reward"] = {"vshape": (self.args.n_agents,)}
            
            groups = {"agents": self.args.n_agents}
            preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=self.args.n_actions)])}
            
            # 创建批次函数
            self.new_batch = lambda: EpisodeBatch(
                scheme,
                groups,
                self.args.batch_size_run,
                env_info["episode_limit"] + 1,
                preprocess=preprocess,
                device=self.args.device,
            )
            
            # 构建控制器和学习器
            self.logger.info("构建控制器和学习器中...")
            self.mac = mac_REGISTRY[self.args.mac](scheme, groups, self.args)
            self.learner = le_REGISTRY[self.args.learner](self.mac, scheme, self.logger, self.args)
            
            if self.args.use_cuda:
                self.learner.cuda()
            
            # 加载模型权重
            if self.args.checkpoint_path and os.path.exists(self.args.checkpoint_path):
                self.logger.info(f"加载模型权重: {self.args.checkpoint_path}")
                
                # 查找时间步目录
                timesteps = [
                    int(name)
                    for name in os.listdir(self.args.checkpoint_path)
                    if name.isdigit() and os.path.isdir(os.path.join(self.args.checkpoint_path, name))
                ]
                
                if not timesteps:
                    raise FileNotFoundError(f"未找到时间步子目录: {self.args.checkpoint_path}")
                
                # 加载最新的时间步
                timestep_to_load = max(timesteps)
                model_path = os.path.join(self.args.checkpoint_path, str(timestep_to_load))
                
                self.learner.load_models(model_path)
                self.logger.info(f"成功加载模型: {model_path}")
            else:
                self.logger.warning("未找到模型路径，将使用随机权重")
            
            self.initialized = True
            self.env_ready = False
            self.logger.info("系统组件构建完成")
            
        except Exception as e:
            self.logger.error(f"构建系统组件失败: {e}")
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
        """
        使用真实模型进行预测
        
        参数:
        - shelf_id: 货架ID
        - goal_id: 目标工作站ID (必须为 1 到 n_goals 之间的整数)
        - max_steps: 最大步数限制
        
        返回:
        - 包含状态、步数、分配的智能体ID和轨迹的字典
        """
        self.ensure_initialized()
        
        # 验证 goal_id 范围
        if goal_id is not None:
            if not (1 <= goal_id <= self.n_goals):
                raise ValueError(f"goal_id {goal_id} 超出有效范围 [1, {self.n_goals}]")
        
        with self._run_lock:
            self._ensure_env_ready()
            
            self.logger.info(f"开始执行任务: 货架={shelf_id}, 目标点={goal_id} (有效范围: 1-{self.n_goals})")
            
            # 添加外部任务
            self.env.add_external_tasks([(shelf_id, goal_id)])
            self.env.assign_task()
            
            # 确定哪个智能体被分配了任务
            assigned_agent_id: Optional[int] = None
            if getattr(self.env, "agent_shelf_map", None):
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
                
                # 保持空闲智能体静止（动作为0）
                if getattr(self.env, "agent_shelf_map", None):
                    idle_agents = [
                        idx
                        for idx in range(self.args.n_agents)
                        if (idx + 1) not in self.env.agent_shelf_map
                    ]
                    if idle_agents:
                        actions[0, idle_agents] = 0
                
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
                }
                
                if self.args.common_reward:
                    post_transition_data["reward"] = [(reward,)]
                else:
                    post_transition_data["reward"] = [tuple(reward)]
                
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

# 创建真实模型服务实例
real_model_service = RealModelService()

@app.get("/")
async def root():
    """根路径，返回API信息"""
    return {
        "message": "AGV任务调度API(真实模型)",
        "version": "2.0.0",
        "docs": "/docs",
        "model_type": "MAPPO",
        "status": "initialized" if real_model_service.initialized else "initializing"
    }

@app.post("/api/task", response_model=TaskResponse)
async def process_task(request: TaskRequest):
    """
    处理AGV任务请求（真实模型版本）
    
    参数:
    - request: 包含任务列表的请求体
    
    返回:
    - TaskResponse: 任务处理结果
    
    注意:
    - 仅支持单个任务下发
    - 使用真实的MAPPO模型进行预测
    - goal_id 必须为 1 到 n_goals 之间的整数
    """
    
    # 检查任务数量
    if len(request.tasks) == 0:
        raise HTTPException(status_code=400, detail="任务列表不能为空")
    
    if len(request.tasks) > 1:
        raise HTTPException(status_code=400, detail="每次请求只支持一个任务")
    
    # 获取第一个任务
    task = request.tasks[0]
    
    # 确保服务已初始化，以获取 n_goals
    real_model_service.ensure_initialized()
    
    # 验证 goal_id 范围
    if task.goal_id is not None:
        max_goals = real_model_service.n_goals
        if not (1 <= task.goal_id <= max_goals):
            raise HTTPException(
                status_code=400, 
                detail=f"goal_id {task.goal_id} 超出有效范围 [1, {max_goals}]。可用的目标点为: {getattr(real_model_service.env, 'goals', '未知')}"
            )
    
    try:
        # 调用真实模型进行预测
        result = real_model_service.predict(task.shelf_id, task.goal_id, request.max_steps)
        
        return TaskResponse(**result)
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        real_model_service.logger.exception("任务执行失败")
        raise HTTPException(status_code=500, detail=f"任务处理失败: {str(e)}")

@app.get("/api/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy" if real_model_service.initialized else "initializing",
        "service": "AGV任务调度API(真实模型)",
        "model_initialized": real_model_service.initialized,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

@app.get("/api/model/info")
async def model_info():
    """获取模型信息"""
    if not real_model_service.initialized:
        return {
            "model_type": "MAPPO",
            "status": "initializing",
            "description": "真实MAPPO模型，基于多智能体强化学习"
        }
    
    goals = getattr(real_model_service.env, 'goals', [])
    
    return {
        "model_type": "MAPPO",
        "version": "2.0.0",
        "description": "真实MAPPO模型，基于多智能体强化学习",
        "supported_tasks": ["agv_path_planning"],
        "n_agents": getattr(real_model_service.args, 'n_agents', 'unknown'),
        "n_actions": getattr(real_model_service.args, 'n_actions', 'unknown'),
        "n_goals": len(goals),
        "goals": {f"{i+1}": goal for i, goal in enumerate(goals)},
        "goal_id_range": f"1..{len(goals)} (inclusive)",
        "device": getattr(real_model_service.args, 'device', 'unknown'),
        "checkpoint_path": getattr(real_model_service.args, 'checkpoint_path', 'unknown')
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
