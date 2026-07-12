import logging
import os
import sys
import threading
import time
from copy import deepcopy
from types import SimpleNamespace as SN
from typing import Any, Dict, List, Optional

# Ensure local src imports work when run via uvicorn
CURRENT_DIR = os.path.dirname(__file__)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import torch as th
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers import REGISTRY as mac_REGISTRY
from envs import REGISTRY as env_REGISTRY, register_smac, register_smacv2
from learners import REGISTRY as le_REGISTRY
from run import args_sanity_check

# FastAPI application
app = FastAPI(title="AGV Task Service", version="1.0.0")


class Task(BaseModel):
    shelf_id: int
    goal_id: Optional[int] = None


class TaskRequest(BaseModel):
    tasks: List[Task]
    max_steps: Optional[int] = None


class AGVService:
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
        self.logger = logging.getLogger("agv_service")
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
        for k, v in updates.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k] = self._recursive_update(base[k], v)
            else:
                base[k] = v
        return base

    def _load_config(self) -> Dict[str, Any]:
        src_dir = os.path.dirname(__file__)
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

        # Service-specific overrides
        config_dict["runner"] = "episode"
        config_dict["batch_size_run"] = 1
        config_dict["render"] = False
        config_dict["evaluate"] = True
        config_dict["test_nepisode"] = 1
        # deployment: allow a long horizon; env will be hard-set to 2000 below
        config_dict["env_args"]["time_limit"] = 2000
        config_dict["env_args"]["key"] = "custom_env:r-bsd_hik-2agnormal-v2"
        config_dict["env_args"]["train_mode"] = False
        config_dict["checkpoint_path"] = (
            "results/models/mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09 22:16:59.099888"
        )
        # Seed is required by the framework; align with the checkpoint naming.
        config_dict["seed"] = 991486068
        config_dict["env_args"]["seed"] = config_dict["seed"]
        return config_dict

    def _build_system(self):
        # Load and sanity check config
        config_dict = self._load_config()
        config_dict = args_sanity_check(config_dict, self.logger)
        args = SN(**config_dict)
        args.device = "cuda" if args.use_cuda else "cpu"

        # Build environment in deploy mode
        self.env = env_REGISTRY[args.env](
            **args.env_args,
            common_reward=args.common_reward,
            reward_scalarisation=args.reward_scalarisation,
        )
        # Ensure the underlying env is not prematurely truncated
        try:
            self.env.unwrapped.max_steps = 2000
            if hasattr(self.env, "_env") and hasattr(self.env._env, "_max_episode_steps"):
                self.env._env._max_episode_steps = 2000
        except Exception:
            pass

        env_info = self.env.get_env_info()
        args.n_agents = env_info["n_agents"]
        args.n_actions = env_info["n_actions"]
        args.state_shape = env_info["state_shape"]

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

        # Build controller and learner, then load checkpoint
        mac = mac_REGISTRY[args.mac](scheme, groups, args)
        learner = le_REGISTRY[args.learner](mac, scheme, self.logger, args)
        if args.use_cuda:
            learner.cuda()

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
            learner.load_models(model_path)
            self.logger.info(f"Loaded models from {model_path}")

        self.args = args
        self.mac = mac
        self.learner = learner
        self.initialized = True
        self.env_ready = False
        self.logger.info("AGV service initialized.")

    def ensure_initialized(self):
        if self.initialized:
            return
        with self._init_lock:
            if not self.initialized:
                self._build_system()

    def _ensure_env_ready(self):
        if self.env_ready:
            return
        self.env.reset()
        self.env_ready = True

    def run_task_blocking(self, task: Task, max_steps: Optional[int] = None) -> Dict[str, Any]:
        self.ensure_initialized()

        with self._run_lock:
            self._ensure_env_ready()

            shelf_id = task.shelf_id
            self.env.add_external_tasks([(task.shelf_id, task.goal_id)])
            self.env.assign_task()

            # Determine which agent got the assignment
            assigned_agent_id: Optional[int] = None
            if getattr(self.env, "agent_shelf_map", None):
                for agent_id, (sid, _gid) in self.env.agent_shelf_map.items():
                    if sid == shelf_id:
                        assigned_agent_id = agent_id
                        break

            batch = self.new_batch()
            t = 0
            self.mac.init_hidden(batch_size=self.args.batch_size_run)
            trajectory: List[List[int]] = []

            terminated = False
            tasks_done = False

            while not terminated:
                pre_transition_data = {
                    "state": [self.env.get_state()],
                    "avail_actions": [self.env.get_avail_actions()],
                    "obs": [self.env.get_obs()],
                }
                batch.update(pre_transition_data, ts=t)

                actions = self.mac.select_actions(batch, t_ep=t, t_env=self.t_env, test_mode=True)
                # Keep idle agents in place (NOOP=0) unless assigned a task.
                if getattr(self.env, "agent_shelf_map", None):
                    idle_agents = [
                        idx
                        for idx in range(self.args.n_agents)
                        if (idx + 1) not in self.env.agent_shelf_map
                    ]
                    if idle_agents:
                        actions[0, idle_agents] = 0
                _, reward, done, truncated, env_info = self.env.step(actions[0])
                done = done or truncated
                if self.args.render:
                    time.sleep(0.08)
                    self.env.render()

                if "agent_points" in env_info:
                    points = env_info["agent_points"]
                    if len(points) == self.args.n_agents and assigned_agent_id:
                        idx = assigned_agent_id - 1
                        x, y = int(points[idx][0]), int(points[idx][1])
                        trajectory.append([x, y])

                tasks_done = False
                if assigned_agent_id and "success_flag_two" in env_info:
                    flags = env_info["success_flag_two"]
                    if len(flags) >= assigned_agent_id and flags[assigned_agent_id - 1]:
                        tasks_done = True
                terminated = done or tasks_done
                if max_steps is not None and t >= max_steps:
                    terminated = True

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

            last_data = {
                "state": [self.env.get_state()],
                "avail_actions": [self.env.get_avail_actions()],
                "obs": [self.env.get_obs()],
            }
            batch.update(last_data, ts=t)

            self.t_env += t

            status = "completed" if tasks_done else "terminated"
            return {
                "status": status,
                "steps": t,
                "task_shelf_id": shelf_id,
                "assigned_agent_id": assigned_agent_id,
                "trajectory": trajectory,
            }


service = AGVService()


@app.get("/")
def start():
    return {"message": "服务启动成功！"}

@app.on_event("startup")
def _startup():
    service.ensure_initialized()


@app.get("/health")
def health():
    return {"status": "ok"}



@app.post("/api/task")
async def submit_task(request: TaskRequest):
    # {"tasks":[{"shelf_id":1,"goal_id":1}]}
    try:
        if len(request.tasks) != 1:
            raise HTTPException(status_code=400, detail="Only one task per request is allowed.")
        # Run on the main thread to allow GUI rendering on macOS.
        result = service.run_task_blocking(request.tasks[0], request.max_steps)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        service.logger.exception("Task execution failed")
        raise HTTPException(status_code=500, detail=str(e))
