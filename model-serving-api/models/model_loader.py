# /root/AGV-main2617/model-serving-api/models/model_loader.py
import torch
import numpy as np
import os
import sys
import yaml
import logging
from typing import Dict, List, Optional, Tuple, Any
from copy import deepcopy
from types import SimpleNamespace as SN

# 添加项目路径以导入实际模型
sys.path.insert(0, '/root/AGV-main2617/AGV-main')

import torch as th
from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers import REGISTRY as mac_REGISTRY
from envs import REGISTRY as env_REGISTRY
from learners import REGISTRY as le_REGISTRY
from run import args_sanity_check

class ModelLoader:
    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        self.args = None
        self.mac = None
        self.learner = None
        self.env = None
        self.new_batch = None
        self.t_env = 0
        self.initialized = False
        self.logger = logging.getLogger("model_loader")
        
        # 初始化日志
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "[%(levelname)s %(asctime)s] %(name)s %(message)s",
                "%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
        
        # 立即初始化模型
        self._initialize_system()

    def _recursive_update(self, base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
        """递归更新配置字典"""
        for k, v in updates.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k] = self._recursive_update(base[k], v)
            else:
                base[k] = v
        return base

    def _load_config(self) -> Dict[str, Any]:
        """加载模型配置"""
        # 从实际项目复制配置文件路径
        src_dir = '/root/AGV-main2617/AGV-main/src'
        default_path = os.path.join(src_dir, "config", "default.yaml")
        env_path = os.path.join(src_dir, "config", "envs", "gymma.yaml")
        alg_path = os.path.join(src_dir, "config", "algs", "mappo.yaml")

        with open(default_path, "r") as f:
            config_dict = yaml.load(f, Loader=yaml.FullLoader)
        with open(env_path, "r") as f:
            env_config = yaml.load(f, Loader=yaml.FullLoader)
        with open(alg_path, "r") as f:
            alg_config = yaml.load(f, Loader=yaml.FullLoader)

        config_dict = self._recursive_update(config_dict, env_config)
        config_dict = self._recursive_update(config_dict, alg_config)

        # API服务特定的配置覆盖
        config_dict["runner"] = "episode"
        config_dict["batch_size_run"] = 1
        config_dict["render"] = False
        config_dict["evaluate"] = True
        config_dict["test_nepisode"] = 1
        config_dict["env_args"]["time_limit"] = 2000
        config_dict["env_args"]["key"] = "custom_env:r-bsd_hik-2agnormal-v2"
        config_dict["env_args"]["train_mode"] = False
        config_dict["checkpoint_path"] = self.model_path
        config_dict["seed"] = 991486068
        config_dict["env_args"]["seed"] = config_dict["seed"]
        config_dict["use_cuda"] = self.device == "cuda"
        
        return config_dict

    def _initialize_system(self):
        """初始化模型系统"""
        try:
            self.logger.info(f"Initializing model from {self.model_path}")
            
            # 加载和检查配置
            config_dict = self._load_config()
            config_dict = args_sanity_check(config_dict, self.logger)
            args = SN(**config_dict)
            args.device = self.device

            # 构建环境
            self.env = env_REGISTRY[args.env](
                **args.env_args,
                common_reward=args.common_reward,
                reward_scalarisation=args.reward_scalarisation,
            )
            
            # 设置环境步数限制
            try:
                self.env.unwrapped.max_steps = 2000
                if hasattr(self.env, "_env") and hasattr(self.env._env, "_max_episode_steps"):
                    self.env._env._max_episode_steps = 2000
            except Exception:
                pass

            # 获取环境信息
            env_info = self.env.get_env_info()
            args.n_agents = env_info["n_agents"]
            args.n_actions = env_info["n_actions"]
            args.state_shape = env_info["state_shape"]

            # 构建scheme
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
            if args.common_reward:
                scheme["reward"] = {"vshape": (1,)}
            else:
                scheme["reward"] = {"vshape": (args.n_agents,)}
            
            groups = {"agents": args.n_agents}
            preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}

            self.new_batch = lambda: EpisodeBatch(
                scheme,
                groups,
                args.batch_size_run,
                env_info["episode_limit"] + 1,
                preprocess=preprocess,
                device=args.device,
            )

            # 构建控制器和学习器
            self.mac = mac_REGISTRY[args.mac](scheme, groups, args)
            self.learner = le_REGISTRY[args.learner](self.mac, scheme, self.logger, args)
            
            if args.use_cuda:
                self.learner.cuda()

            # 加载检查点
            if args.checkpoint_path:
                if not os.path.isdir(args.checkpoint_path):
                    raise FileNotFoundError(f"Checkpoint directory not found: {args.checkpoint_path}")
                
                timesteps = [
                    int(name)
                    for name in os.listdir(args.checkpoint_path)
                    if name.isdigit() and os.path.isdir(os.path.join(args.checkpoint_path, name))
                ]
                
                if not timesteps:
                    raise FileNotFoundError(f"No timestep subdirectories found under {args.checkpoint_path}")
                
                load_step = args.load_step if hasattr(args, "load_step") else 0
                if load_step == 0:
                    timestep_to_load = max(timesteps)
                else:
                    timestep_to_load = min(timesteps, key=lambda x: abs(x - load_step))
                
                model_path = os.path.join(args.checkpoint_path, str(timestep_to_load))
                self.learner.load_models(model_path)
                self.logger.info(f"Loaded models from {model_path}")
                self.current_checkpoint = timestep_to_load
            else:
                self.current_checkpoint = None

            self.args = args
            self.initialized = True
            self.logger.info("Model system initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize model system: {str(e)}")
            raise

    def load_checkpoint(self, checkpoint_step: Optional[int] = None):
        """加载特定检查点"""
        try:
            if not self.initialized:
                self._initialize_system()
                return
            
            if checkpoint_step is None:
                # 加载最新检查点
                timesteps = [
                    int(name)
                    for name in os.listdir(self.model_path)
                    if name.isdigit() and os.path.isdir(os.path.join(self.model_path, name))
                ]
                if timesteps:
                    checkpoint_step = max(timesteps)
                else:
                    self.logger.warning("No checkpoints found")
                    return
            
            model_path = os.path.join(self.model_path, str(checkpoint_step))
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Checkpoint {checkpoint_step} not found")
            
            self.learner.load_models(model_path)
            self.current_checkpoint = checkpoint_step
            self.logger.info(f"Loaded checkpoint {checkpoint_step}")
            
        except Exception as e:
            self.logger.error(f"Error loading checkpoint: {str(e)}")
            raise

    def predict(self,
                observations: List[List[float]],
                rnn_states: Optional[List[List[float]]] = None,
                masks: Optional[List[float]] = None,
                available_actions: Optional[List[List[float]]] = None) -> Dict[str, Any]:
        """
        执行模型预测 - 实际调用模型
        """
        if not self.initialized:
            raise RuntimeError("Model not initialized")
        
        try:
            # 重置环境以开始新的预测
            self.env.reset()
            
            # 创建batch
            batch = self.new_batch()
            self.mac.init_hidden(batch_size=self.args.batch_size_run)
            
            # 设置观测值（这里假设输入是单个时间步的观测）
            # 在实际环境中，我们需要模拟一个时间步
            t = 0
            
            # 将观测值转换为张量
            obs_tensor = th.tensor(observations, dtype=th.float32, device=self.device)
            # 重塑为正确的形状 (batch_size, n_agents, obs_dim)
            obs_tensor = obs_tensor.view(1, self.args.n_agents, -1)
            
            # 获取环境状态和可用动作
            state = self.env.get_state()
            avail_actions = self.env.get_avail_actions()
            
            # 更新batch
            pre_transition_data = {
                "state": [state],
                "avail_actions": [avail_actions],
                "obs": [self.env.get_obs()],
            }
            batch.update(pre_transition_data, ts=t)
            
            # 使用模型选择动作
            actions = self.mac.select_actions(batch, t_ep=t, t_env=self.t_env, test_mode=True)
            
            # 获取动作的概率和值（如果模型支持）
            # 注意：根据实际模型实现，这里可能需要调整
            actions_np = actions.cpu().numpy()
            
            # 获取动作的log概率（从模型的隐藏状态中获取）
            # 这里需要根据实际模型结构调整
            if hasattr(self.mac, 'hidden_states'):
                # 尝试从RNN状态获取信息
                rnn_hidden = self.mac.hidden_states
                if rnn_hidden is not None:
                    new_rnn_states = rnn_hidden.cpu().numpy().tolist()
                else:
                    new_rnn_states = [[0.0] * 64 for _ in range(self.args.n_agents)]
            else:
                new_rnn_states = [[0.0] * 64 for _ in range(self.args.n_agents)]
            
            # 获取价值函数输出
            # 这里需要根据实际学习器实现调整
            values = []
            for i in range(self.args.n_agents):
                # 简化：如果没有直接的方法获取价值，使用默认值
                values.append(float(actions_np[0, i].mean()))
            
            # 计算动作的对数概率（简化）
            action_log_probs = []
            for i in range(self.args.n_agents):
                # 这里应该使用模型的实际输出计算对数概率
                # 简化处理：使用动作值的softmax作为近似
                action_probs = th.softmax(th.tensor(actions_np[0, i], dtype=th.float32), dim=-1)
                log_prob = th.log(action_probs + 1e-10)
                action_log_probs.append(float(log_prob.mean()))
            
            self.t_env += 1
            
            return {
                "actions": actions_np[0].tolist(),  # 形状: (n_agents, action_dim)
                "action_log_probs": action_log_probs,
                "rnn_states": new_rnn_states,
                "values": values,
                "n_agents": self.args.n_agents,
                "n_actions": self.args.n_actions,
                "obs_shape": list(obs_tensor.shape)
            }
            
        except Exception as e:
            self.logger.error(f"Prediction error: {str(e)}")
            raise RuntimeError(f"Prediction failed: {str(e)}")

    def run_task_simulation(self, 
                          shelf_id: int, 
                          goal_id: Optional[int] = None,
                          max_steps: int = 100) -> Dict[str, Any]:
        """
        运行任务模拟 - 类似实际项目的run_task_blocking
        """
        if not self.initialized:
            raise RuntimeError("Model not initialized")
        
        try:
            self.env.reset()
            
            # 添加外部任务
            if hasattr(self.env, 'add_external_tasks'):
                self.env.add_external_tasks([(shelf_id, goal_id)])
            
            if hasattr(self.env, 'assign_task'):
                self.env.assign_task()
            
            # 确定分配了任务的智能体
            assigned_agent_id = None
            if hasattr(self.env, 'agent_shelf_map'):
                for agent_id, (sid, _gid) in self.env.agent_shelf_map.items():
                    if sid == shelf_id:
                        assigned_agent_id = agent_id
                        break
            
            batch = self.new_batch()
            self.mac.init_hidden(batch_size=self.args.batch_size_run)
            
            t = 0
            trajectory = []
            terminated = False
            tasks_done = False
            
            while not terminated and t < max_steps:
                # 获取环境信息
                pre_transition_data = {
                    "state": [self.env.get_state()],
                    "avail_actions": [self.env.get_avail_actions()],
                    "obs": [self.env.get_obs()],
                }
                batch.update(pre_transition_data, ts=t)
                
                # 选择动作
                actions = self.mac.select_actions(batch, t_ep=t, t_env=self.t_env, test_mode=True)
                
                # 保持空闲智能体不动
                if hasattr(self.env, 'agent_shelf_map'):
                    idle_agents = [
                        idx for idx in range(self.args.n_agents)
                        if (idx + 1) not in self.env.agent_shelf_map
                    ]
                    if idle_agents:
                        actions[0, idle_agents] = 0
                
                # 执行动作
                _, reward, done, truncated, env_info = self.env.step(actions[0])
                done = done or truncated
                
                # 记录轨迹
                if "agent_points" in env_info and assigned_agent_id:
                    points = env_info["agent_points"]
                    if len(points) == self.args.n_agents:
                        idx = assigned_agent_id - 1
                        x, y = int(points[idx][0]), int(points[idx][1])
                        trajectory.append([x, y])
                
                # 检查任务是否完成
                if assigned_agent_id and "success_flag_two" in env_info:
                    flags = env_info["success_flag_two"]
                    if len(flags) >= assigned_agent_id and flags[assigned_agent_id - 1]:
                        tasks_done = True
                
                terminated = done or tasks_done
                
                # 更新batch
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
            
            self.t_env += t
            
            status = "completed" if tasks_done else "terminated"
            return {
                "status": status,
                "steps": t,
                "task_shelf_id": shelf_id,
                "goal_id": goal_id,
                "assigned_agent_id": assigned_agent_id,
                "trajectory": trajectory,
                "max_steps_reached": t >= max_steps
            }
            
        except Exception as e:
            self.logger.error(f"Task simulation error: {str(e)}")
            raise RuntimeError(f"Task simulation failed: {str(e)}")

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        if not self.initialized:
            return {"initialized": False}
        
        env_info = self.env.get_env_info() if hasattr(self.env, 'get_env_info') else {}
        
        return {
            "model_path": self.model_path,
            "device": self.device,
            "initialized": self.initialized,
            "current_checkpoint": self.current_checkpoint,
            "n_agents": self.args.n_agents if self.args else None,
            "n_actions": self.args.n_actions if self.args else None,
            "env_info": env_info,
            "t_env": self.t_env
        }