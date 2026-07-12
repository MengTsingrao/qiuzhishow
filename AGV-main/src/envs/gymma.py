from collections.abc import Iterable
import warnings

import gymnasium as gym
from gymnasium.spaces import flatdim
from gymnasium.wrappers import TimeLimit
import numpy as np
import random
from collections import defaultdict, deque
from .multiagentenv import MultiAgentEnv
from .wrappers import FlattenObservation
# import envs.pretrained as pretrained  # noqa
from .custom_map import map_str
from plan.astar import Astar

try:
    from .pz_wrapper import PettingZooWrapper  # noqa
except ImportError:
    warnings.warn(
        "PettingZoo is not installed, so these environments will not be available! To install, run `pip install pettingzoo`"
    )

try:
    from .vmas_wrapper import VMASWrapper  # noqa
except ImportError:
    warnings.warn(
        "VMAS is not installed, so these environments will not be available! To install, run `pip install 'vmas[gymnasium]'`"
    )

def _count_valid_shelfs_id():
    """统计 map_str 里所有 'x' 的数量，作为 shelf 总数"""
    lines = [line.rstrip("\n") for line in map_str.strip().split("\n")]
    count = 0
    for y, line in enumerate(lines):
        for x, ch in enumerate(line):
            if ch.lower() == "x":
                count += 1
    return count


def _shelf_id_to_pos(shelf_id: int):
    """根据 shelf_id 返回 (x, y) 坐标，id 从 1 开始"""
    lines = [line.rstrip("\n") for line in map_str.strip().split("\n")]
    cargo_coords = []
    for y, line in enumerate(lines):
        for x, ch in enumerate(line):
            if ch.lower() == "x":
                cargo_coords.append((x, y))  # (x, y)

    shelf_id -= 1
    if shelf_id < 0 or shelf_id >= len(cargo_coords):
        raise ValueError(f"Invalid shelf_id: {shelf_id+1}. Valid range is 1 to {len(cargo_coords)}")
    return cargo_coords[shelf_id]

class TrajectoryPoint:
    def __init__(self, n_agent):
        self.n_agent = n_agent
        self._track_point = {i: [] for i in range(n_agent)}

    def update(self, points):
        """
        对增加每个智能体的轨迹路径点
        """
        if len(points) != self.n_agent:
            raise ValueError("The number of points is not equal to the number of agents")
        for idx, point in enumerate(points):
            self._track_point[idx].append(point)

    def remove(self):
        """
        清空所有路径轨迹点
        """
        for idx in self._track_point:
            self._track_point[idx] = []

    def output_point(self):
        """
        输出每个智能体经过的轨迹路径点
        """
        for idx in self._track_point:
            print(f"Agent {idx} track point: {self._track_point[idx]}")
            return idx, self._track_point[idx]


class GymmaWrapper(MultiAgentEnv):
    def __init__(
        self,
        key,
        time_limit,
        pretrained_wrapper,
        seed,
        common_reward,
        reward_scalarisation,
        verbose=False,
        train_mode=True,
        **kwargs,
    ):
        self.debug_log = verbose
        self._env = gym.make(f"{key}", **kwargs)
        self._env = TimeLimit(self._env, max_episode_steps=time_limit)
        self._env = FlattenObservation(self._env)

        # if pretrained_wrapper:
        #     self._env = getattr(pretrained, pretrained_wrapper)(self._env)

        self.n_agents = self._env.unwrapped.n_agents
        self.episode_limit = time_limit
        self._obs = None
        self._info = None

        self.longest_action_space = max(self._env.action_space, key=lambda x: x.n)
        self.longest_observation_space = max(
            self._env.observation_space, key=lambda x: x.shape
        )

        self._seed = seed
        try:
            self._env.unwrapped.seed(self._seed)
        except:
            self._env.reset(seed=self._seed)

        self.common_reward = common_reward
        if self.common_reward:
            if reward_scalarisation == "sum":
                self.reward_agg_fn = lambda rewards: sum(rewards)
            elif reward_scalarisation == "mean":
                self.reward_agg_fn = lambda rewards: sum(rewards) / len(rewards)
            else:
                raise ValueError(
                    f"Invalid reward_scalarisation: {reward_scalarisation} (only support 'sum' or 'mean')"
                )

        """
        统一管理 RWARE 的任务分配 & 路径规划：

        - train_mode=True（训练阶段）：
            * 任务无限：小车永远有货搬
            * 每当有空闲小车，就从所有货架中随机挑新的 shelf_id
            * 不会选择当前正在被搬运的货架（避免冲突）

        - train_mode=False（部署阶段）：
            * 不自动生成任务
            * 外部系统通过 add_external_tasks(...) 不定时下发 (shelf_id, goal_id)
            * 有空闲小车且 pending_tasks 非空时分配任务
            * 任务完成后释放小车，等待下一批外部任务
        """

        self.unwrapped = self._env.unwrapped
        self.train_mode = train_mode

        # 固定初始位置 (y, x)
        self.init_agent_pos = [
            (52, 2), (52, 3), (52, 5), (52, 6),
            (52, 8), (52, 9), (52, 11), (52, 12),
            (52, 14), (52, 15), (52, 17), (52, 18),
        ]

        # 固定目标点 G
        self.goals = [(7, 55), (13, 54), (16, 54)]  # (x, y)
        self.unwrapped.goals = self.goals

        self.total_shelf_num = _count_valid_shelfs_id()

        # 所有货架 id 列表 [1..N]，训练阶段当作任务池
        self.all_shelf_ids = list(range(1, self.total_shelf_num + 1))

        # A*，restricted_ports 使用 init_agent_pos
        self.astar = Astar(map_str, self.init_agent_pos)

        # 任务相关
        self.unassigned_shelfs = []
        self.assigned_shelfs = []
        self.finished_shelfs = []

        self.unassigned_agents = []
        self.assigned_agents = []
        # agend_id -> (shelf_id, goal_idx)
        self.agent_shelf_map = {}

        # 部署模式用：外部下发的任务队列 (shelf_id, goal_id_or_None)
        self.pending_tasks = deque()

        # 训练模式用：reset 时的初始请求队列（给 env.reset options 用）
        self.initial_request_queue = []

        # Track the path of each agent
        self.tp = TrajectoryPoint(self.n_agents)

    def _log_debug(self, msg: str):
        if self.debug_log:
            print(msg)

    def _pad_observation(self, obs):
        return [
            np.pad(
                o,
                (0, self.longest_observation_space.shape[0] - len(o)),
                "constant",
                constant_values=0,
            )
            for o in obs
        ]

    def step(self, actions):
        # 传递给地图，小车的目标货物id和G点id
        self.unwrapped.agent_shelf_map = self.agent_shelf_map
        """Returns obss, reward, terminated, truncated, info"""
        actions = [int(a) for a in actions]
        self._log_debug(f"actions: {actions}")
        obs, reward, done, truncated, self._info = self._env.step(actions)
        self._obs = self._pad_observation(obs)

        if self.common_reward and isinstance(reward, Iterable):
            reward = float(self.reward_agg_fn(reward))
        elif not self.common_reward and not isinstance(reward, Iterable):
            warnings.warn(
                "common_reward is False but received scalar reward from the environment, returning reward as is"
            )
        # self.output_path() # 测试时启动，关键输出轨迹 TODO 部署按实际需求修改
        self.post_step(self._info)
        if isinstance(done, Iterable):
            done = all(done)
        return self._obs, reward, done, truncated, self._info

    # 输出轨迹
    def output_path(self):
        info = self._info
        if "agent_points" in info:
            if len(info["agent_points"]) == self.n_agents:
                self.tp.update(info["agent_points"])
            else:
                print("agent_points length error!!")

        # 这里兼容 success_flag_one / success_flag_two
        flag_one = info.get("success_flag_one", None)
        flag_two = info.get("success_flag_two", None)
        any_success = False
        if flag_one is not None and any(flag_one):
            any_success = True
        if flag_two is not None and any(flag_two):
            any_success = True
        if any_success:
            idx, path = self.tp.output_point()
            self.tp.remove()
            return idx, path
        return -1, []


    def get_obs(self):
        """Returns all agent observations in a list"""
        return self._obs

    def get_obs_agent(self, agent_id):
        """Returns observation for agent_id"""
        raise self._obs[agent_id]

    def get_obs_size(self):
        """Returns the shape of the observation"""
        return flatdim(self.longest_observation_space)

    def get_state(self):
        return np.concatenate(self._obs, axis=0).astype(np.float32)

    def get_state_size(self):
        """Returns the shape of the state"""
        if hasattr(self._env.unwrapped, "state_size"):
            return self._env.unwrapped.state_size
        return self.n_agents * flatdim(self.longest_observation_space)

    def get_avail_actions(self):
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)
        return avail_actions

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id"""
        valid = flatdim(self._env.action_space[agent_id]) * [1]
        invalid = [0] * (self.longest_action_space.n - len(valid))
        return valid + invalid

    def get_total_actions(self):
        """Returns the total number of actions an agent could ever take"""
        # TODO: This is only suitable for a discrete 1 dimensional action space for each agent
        return flatdim(self.longest_action_space)

    def deep_reset(self, seed=None, options=None):
        """Returns initial observations and info"""
        obs, info = self._env.reset(seed=seed, options=options)
        self._obs = self._pad_observation(obs)
        return self._obs, info

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()

    def seed(self, seed=None):
        return self._env.unwrapped.seed(seed)

    def save_replay(self):
        pass

    def get_stats(self):
        return {}

    #########################新加####################
    def _reset_internal_train(self):
        """训练模式：episode 重置时，任务无限，从任务池随机出一批起始任务。"""
        self.unassigned_agents = [i + 1 for i in range(self.n_agents)]
        self.assigned_agents = []
        self.agent_shelf_map.clear()

        self.assigned_shelfs = []
        self.finished_shelfs = []

        # 从所有货架 [1..N] 中随机选择一批，作为“第一批任务”
        all_ids = self.all_shelf_ids
        if len(all_ids) >= self.n_agents:
            initial_request = random.sample(all_ids, self.n_agents)
        else:
            initial_request = all_ids

        self.unassigned_shelfs = initial_request.copy()
        self.initial_request_queue = initial_request
    
    def _reset_internal_deploy(self):
        """
        部署模式：episode 重置时，不自动生成任务。
        - 保留 pending_tasks（假设外部系统管理任务生命周期）
        - 小车全部空闲
        - 将 pending_tasks 中的 shelf_id 同步到 request_queue
        """
        self.unassigned_agents = [i + 1 for i in range(self.n_agents)]
        self.assigned_agents = []
        self.agent_shelf_map.clear()

        self.assigned_shelfs = []
        self.finished_shelfs = []

        # 不自动生成任务，unassigned_shelfs 由 assign_task_deploy 决定
        self.unassigned_shelfs = []

        # 当前挂起任务对应的所有货架，用于 reset 时告诉环境有哪些请求
        shelf_ids = sorted({shelf_id for (shelf_id, _goal_id) in self.pending_tasks})
        self.initial_request_queue = shelf_ids

    def reset(self, seed=None, options=None):
        """
        封装 env.reset：

        训练模式：
        - 重置内部状态
        - options = {"request_queue_index": [...], "agent_pos": init_agent_pos[:n_agents]}
        - 调用 A* 初始分配任务并下发路径

        部署模式：
        - 重置内部状态
        - options = {"agent_pos": init_agent_pos[:n_agents], "request_queue_index": 当前 pending_tasks 对应的所有 shelf_id}
        - 不自动生成任务，等待外部 add_external_tasks + assign_task_deploy
        """
        if self.train_mode:
            self._reset_internal_train()
            options = {
                "request_queue_index": self.initial_request_queue,
                "agent_pos": self.init_agent_pos[: self.n_agents],
            }
        else:
            self._reset_internal_deploy()
            options = {
                "request_queue_index": self.initial_request_queue,
                "agent_pos": self.init_agent_pos[: self.n_agents],
            }

        # 这里的 obs 不需要传给上层 runner，用 env.get_obs 就行，但我们返回以便有需要时可用
        obs, info = self.deep_reset(seed=seed, options=options)

        # 训练模式：episode 开始就先分一波任务
        if self.train_mode:
            self.assign_task()

        # 部署模式：此时只是 reset，真正分配要等外部下发任务后再 assign_task()
        return obs, info

    def add_external_tasks(self, shelf_goal_pairs):
        """
        部署模式：外部系统调用，添加任务。
        shelf_goal_pairs: List[(shelf_id, goal_id_or_None)]
          - shelf_id: 1..total_shelf_num
          - goal_id_or_None: 1..len(self.goals) 或 None（表示随机 G 点）
        """
        new_shelfs = set()
        for shelf_id, goal_id in shelf_goal_pairs:
            # 避免与当前已经分配或挂起的任务重复
            if shelf_id in self.assigned_shelfs:
                continue
            if any(sid == shelf_id for (sid, _g) in self.pending_tasks):
                continue

            self.pending_tasks.append((shelf_id, goal_id))
            new_shelfs.add(shelf_id)

        # 通知环境：这些货架进入“请求队列”
        if new_shelfs:
            self.unwrapped.down_add_request_shelfs(list(new_shelfs))
            print(f"[RWARETaskManager] External tasks added, shelves={list(new_shelfs)}")

    def _assign_goal(self):
        goal_count = len(self.goals)
        return random.randint(1, goal_count) if goal_count > 0 else None

    def _best_agent_for_shelf(self, shelf_id: int):
        """选距离该 shelf 最近的空闲小车"""
        min_dist = float("inf")
        best_agent_id = None
        shelf_x, shelf_y = _shelf_id_to_pos(shelf_id)  # (x, y)

        for agent_id in self.unassigned_agents:
            a = self.unwrapped.agents[agent_id - 1]
            # 环境中是 (x, y)，我们想要 (y, x) 方便和 map 对齐
            agent_y, agent_x = int(a.y), int(a.x)
            d = abs(shelf_x - agent_x) + abs(shelf_y - agent_y)
            if d < min_dist:
                min_dist = d
                best_agent_id = agent_id
        return best_agent_id

    def _assign_task_train(self):
        """
        训练模式：
        - 如果 unassigned_shelfs 为空但还有空闲小车，则从任务池中补充新任务
        - 为 unassigned_shelfs 分配最近的小车，并规划三阶段路径
        - 下发 set_shelf_pos / set_goal_pos / set_astar_path
        - 通知环境 down_add_request_shelfs（训练模式下 request queue 完全由我们控制）
        """
        # 如果当前没有待分配的货物，但还有空闲小车，则从任务池补货
        if not self.unassigned_shelfs and self.unassigned_agents:
            occupied_shelf_ids = set(self.assigned_shelfs)
            available_shelf_ids = [sid for sid in self.all_shelf_ids if sid not in occupied_shelf_ids]

            if not available_shelf_ids:
                available_shelf_ids = self.all_shelf_ids

            num_new = min(len(available_shelf_ids), len(self.unassigned_agents))
            new_shelfs = random.sample(available_shelf_ids, num_new)
            self.unassigned_shelfs.extend(new_shelfs)
            self._log_debug(f"[RWARETaskManager] [train] Refill tasks, new shelves: {new_shelfs}")

        aux_shelfs = []

        for shelf_id in list(self.unassigned_shelfs):
            if not self.unassigned_agents:
                break

            nearest_agent_id = self._best_agent_for_shelf(shelf_id)
            if nearest_agent_id is None:
                continue

            self.unassigned_agents.remove(nearest_agent_id)
            self.assigned_agents.append(nearest_agent_id)

            aux_goal = self._assign_goal()
            self.agent_shelf_map[nearest_agent_id] = (shelf_id, aux_goal)

            # 下发目标货物位置 & 目标点位
            shelf_pos = _shelf_id_to_pos(shelf_id)  # (x, y)
            agent_obj = self.unwrapped.agents[nearest_agent_id - 1]
            agent_obj.set_shelf_pos(shelf_pos)
            agent_obj.set_goal_pos(self.goals[aux_goal - 1])

            # 一阶段：从当前 agent 位置到货架
            start = (int(agent_obj.y), int(agent_obj.x))  # (y, x)
            shelf_obj = self.unwrapped.shelfs[shelf_id - 1]
            end = shelf_obj.get_pos()  # (x, y)
            traj1, _ = self.astar.plan_one_stage(start, (end[1], end[0]))
            # 第二阶段：从货架到 G
            start2 = shelf_obj.get_pos()  # (x, y)
            goal_xy = self.goals[aux_goal - 1]
            traj2, _ = self.astar.plan_two_stage(
                (start2[1], start2[0]), (goal_xy[1], goal_xy[0])
            )
            # 第三阶段：从 G 回到货架
            start3 = goal_xy
            end3 = shelf_obj.get_pos()
            traj3, _ = self.astar.plan_two_stage(
                (start3[1], start3[0]), (end3[1], end3[0])
            )

            agent_obj.set_astar_path((traj1, traj2[1:], traj3[1:]))

            self._log_debug(
                f"[RWARETaskManager] [train] Assign agent {nearest_agent_id} "
                f"-> shelf {shelf_id}, goal {aux_goal}, "
                f"traj1_len={len(traj1)}, traj2_len={len(traj2)}, traj3_len={len(traj3)}"
            )
            aux_shelfs.append(shelf_id)

        if aux_shelfs:
            for shelf_id in aux_shelfs:
                if shelf_id in self.unassigned_shelfs:
                    self.unassigned_shelfs.remove(shelf_id)
                if shelf_id not in self.assigned_shelfs:
                    self.assigned_shelfs.append(shelf_id)

            self.unwrapped.down_add_request_shelfs(aux_shelfs)
        else:
            # 训练模式下一般很少进这里
            self._log_debug("[RWARETaskManager] [train] No shelves to assign.")
    
    def _assign_task_deploy(self):
        """
        部署模式：
        - 不自动生成任务
        - 从 pending_tasks 中取 (shelf_id, goal_id)，为空闲小车分配任务
        - 注意：down_add_request_shelfs 在 add_external_tasks 时已经调用过，这里不再调用
        """
        if not self.pending_tasks or not self.unassigned_agents:
            return

        # 简单策略：按 pending_tasks 的顺序取任务
        # 对每个任务，用最近的小车来执行
        requeue = deque()

        while self.unassigned_agents and self.pending_tasks:
            shelf_id, goal_id = self.pending_tasks.popleft()

            # 如果这个货架正在被搬运，跳过，稍后重排
            if shelf_id in self.assigned_shelfs:
                requeue.append((shelf_id, goal_id))
                continue

            nearest_agent_id = self._best_agent_for_shelf(shelf_id)
            if nearest_agent_id is None:
                requeue.append((shelf_id, goal_id))
                continue

            self.unassigned_agents.remove(nearest_agent_id)
            self.assigned_agents.append(nearest_agent_id)

            # goal_id 可能为 None，则随机选一个
            if goal_id is None:
                aux_goal = self._assign_goal()
            else:
                aux_goal = int(goal_id)
            self.agent_shelf_map[nearest_agent_id] = (shelf_id, aux_goal)

            shelf_pos = _shelf_id_to_pos(shelf_id)  # (x, y)
            agent_obj = self.unwrapped.agents[nearest_agent_id - 1]
            agent_obj.set_shelf_pos(shelf_pos)
            agent_obj.set_goal_pos(self.goals[aux_goal - 1])

            # 一阶段：从当前 agent 位置到货架
            start = (int(agent_obj.y), int(agent_obj.x))
            shelf_obj = self.unwrapped.shelfs[shelf_id - 1]
            end = shelf_obj.get_pos()
            traj1, _ = self.astar.plan_one_stage(start, (end[1], end[0]))

            # 第二阶段：从货架到 G
            start2 = shelf_obj.get_pos()
            goal_xy = self.goals[aux_goal - 1]
            traj2, _ = self.astar.plan_two_stage(
                (start2[1], start2[0]), (goal_xy[1], goal_xy[0])
            )

            # 第三阶段：从 G 回到货架
            start3 = goal_xy
            end3 = shelf_obj.get_pos()
            traj3, _ = self.astar.plan_two_stage(
                (start3[1], start3[0]), (end3[1], end3[0])
            )

            agent_obj.set_astar_path((traj1, traj2[1:], traj3[1:]))

            self._log_debug(
                f"[RWARETaskManager] [deploy] Assign agent {nearest_agent_id} "
                f"-> shelf {shelf_id}, goal {aux_goal}, "
                f"traj1_len={len(traj1)}, traj2_len={len(traj2)}, traj3_len={len(traj3)}"
            )

            if shelf_id not in self.assigned_shelfs:
                self.assigned_shelfs.append(shelf_id)

        # 把没分配出去的任务放回队列
        while requeue:
            self.pending_tasks.append(requeue.popleft())

    def assign_task(self):
        """对外统一调用：内部根据 train_mode 选择不同逻辑"""
        if self.train_mode:
            self._assign_task_train()
        else:
            self._assign_task_deploy()

    def release_task(self, agent_ids):
        """
        成功送回货架后释放小车：
        - agent_shelf_map 中删除
        - 标记 shelf 已完成
        - unwrapped.down_remove_request_shelfs 通知环境
        """
        aux_shelfs = []
        for agent_id in agent_ids:
            if agent_id not in self.agent_shelf_map:
                continue
            shelf_id, _ = self.agent_shelf_map.pop(agent_id)

            if agent_id in self.assigned_agents:
                self.assigned_agents.remove(agent_id)
            if agent_id not in self.unassigned_agents:
                self.unassigned_agents.append(agent_id)

            if shelf_id in self.assigned_shelfs:
                self.assigned_shelfs.remove(shelf_id)
            if shelf_id not in self.finished_shelfs:
                self.finished_shelfs.append(shelf_id)

            aux_shelfs.append(shelf_id)

        if aux_shelfs:
            self._log_debug(f"[RWARETaskManager] Release shelves {aux_shelfs}, agents {agent_ids}")
            self.unwrapped.down_remove_request_shelfs(aux_shelfs)

    def post_step(self, env_info: dict):
        """
        每一步 env.step 之后调用：
        - 根据 info['success_flag_two'] = [bool,...] 判断哪些小车完成第三阶段
        - 释放这些小车
        - 再尝试调用 assign_task()（训练模式会无限补任务，部署模式根据 pending_tasks 决定）
        """
        flags_two = env_info.get("success_flag_two", None)
        if flags_two is None:
            return

        release_agent_ids = []
        for idx, flag in enumerate(flags_two):
            if flag:
                release_agent_ids.append(idx + 1)

        if release_agent_ids:
            print(f"[RWARETaskManager] Agents finished stage 3: {release_agent_ids}")
            self.release_task(release_agent_ids)
            # 再尝试分配新任务（训练=无限任务，部署=看 pending_tasks）
            self.assign_task()


# class RWARETaskManager:
#     """
#     统一管理 RWARE 的任务分配 & 路径规划：

#     - train_mode=True（训练阶段）：
#         * 任务无限：小车永远有货搬
#         * 每当有空闲小车，就从所有货架中随机挑新的 shelf_id
#         * 不会选择当前正在被搬运的货架（避免冲突）

#     - train_mode=False（部署阶段）：
#         * 不自动生成任务
#         * 外部系统通过 add_external_tasks(...) 不定时下发 (shelf_id, goal_id)
#         * 有空闲小车且 pending_tasks 非空时分配任务
#         * 任务完成后释放小车，等待下一批外部任务
#     """
#     def __init__(self, env, train_mode: bool=True):
#         self.env = env
#         self.unwrapped = getattr(env, "unwrapped", env)
#         self.train_mode = train_mode

#         # 固定初始位置 (y, x)
#         self.init_agent_pos = [
#             (52, 2), (52, 3), (52, 5), (52, 6),
#             (52, 8), (52, 9), (52, 11), (52, 12),
#             (52, 14), (52, 15), (52, 17), (52, 18),
#         ]

#         # 固定目标点 G
#         self.goals = [(7, 55), (13, 54), (16, 54)]  # (x, y)
#         self.unwrapped.goals = self.goals

#         self.n_agents = self.unwrapped.n_agents
#         self.total_shelf_num = _count_valid_shelfs_id()

#         # 所有货架 id 列表 [1..N]，训练阶段当作任务池
#         self.all_shelf_ids = list(range(1, self.total_shelf_num + 1))

#         # A*，restricted_ports 使用 init_agent_pos
#         self.astar = Astar(map_str, self.init_agent_pos)

#         # 任务相关
#         self.unassigned_shelfs = []
#         self.assigned_shelfs = []
#         self.finished_shelfs = []

#         self.unassigned_agents = []
#         self.assigned_agents = []
#         # agend_id -> (shelf_id, goal_idx)
#         self.agent_shelf_map = {}

#         # 部署模式用：外部下发的任务队列 (shelf_id, goal_id_or_None)
#         self.pending_tasks = deque()

#         # 训练模式用：reset 时的初始请求队列（给 env.reset options 用）
#         self.initial_request_queue = []

#     def _reset_internal_train(self):
#         """训练模式：episode 重置时，任务无限，从任务池随机出一批起始任务。"""
#         self.unassigned_agents = [i + 1 for i in range(self.n_agents)]
#         self.assigned_agents = []
#         self.agent_shelf_map.clear()

#         self.assigned_shelfs = []
#         self.finished_shelfs = []

#         # 从所有货架 [1..N] 中随机选择一批，作为“第一批任务”
#         all_ids = self.all_shelf_ids
#         if len(all_ids) >= len(self.n_agents):
#             initial_request = random.sample(all_ids, len(self.n_agents))
#         else:
#             initial_request = all_ids

#         self.unassigned_shelfs = initial_request.copy()
#         self.initial_request_queue = initial_request
    
#     def _reset_internal_deploy(self):
#         """
#         部署模式：episode 重置时，不自动生成任务。
#         - 保留 pending_tasks（假设外部系统管理任务生命周期）
#         - 小车全部空闲
#         - 将 pending_tasks 中的 shelf_id 同步到 request_queue
#         """
#         self.unassigned_agents = [i + 1 for i in range(self.n_agents)]
#         self.assigned_agents = []
#         self.agent_shelf_map.clear()

#         self.assigned_shelfs = []
#         self.finished_shelfs = []

#         # 不自动生成任务，unassigned_shelfs 由 assign_task_deploy 决定
#         self.unassigned_shelfs = []

#         # 当前挂起任务对应的所有货架，用于 reset 时告诉环境有哪些请求
#         shelf_ids = sorted({shelf_id for (shelf_id, _goal_id) in self.pending_tasks})
#         self.initial_request_queue = shelf_ids

#     def reset_env(self):
#         """
#         封装 env.reset：

#         训练模式：
#         - 重置内部状态
#         - options = {"request_queue_index": [...], "agent_pos": init_agent_pos[:n_agents]}
#         - 调用 A* 初始分配任务并下发路径

#         部署模式：
#         - 重置内部状态
#         - options = {"agent_pos": init_agent_pos[:n_agents], "request_queue_index": 当前 pending_tasks 对应的所有 shelf_id}
#         - 不自动生成任务，等待外部 add_external_tasks + assign_task_deploy
#         """
#         if self.train_mode:
#             self._reset_internal_train()
#             options = {
#                 "request_queue_index": self.initial_request_queue,
#                 "agent_pos": self.init_agent_pos[: self.n_agents],
#             }
#         else:
#             self._reset_internal_deploy()
#             options = {
#                 "request_queue_index": self.initial_request_queue,
#                 "agent_pos": self.init_agent_pos[: self.n_agents],
#             }

#         # 这里的 obs 不需要传给上层 runner，用 env.get_obs 就行，但我们返回以便有需要时可用
#         obs, info = self.env.reset(options=options)

#         # 训练模式：episode 开始就先分一波任务
#         if self.train_mode:
#             self.assign_task()

#         # 部署模式：此时只是 reset，真正分配要等外部下发任务后再 assign_task()
#         return obs, info

#     def add_external_tasks(self, shelf_goal_pairs):
#         """
#         部署模式：外部系统调用，添加任务。
#         shelf_goal_pairs: List[(shelf_id, goal_id_or_None)]
#           - shelf_id: 1..total_shelf_num
#           - goal_id_or_None: 1..len(self.goals) 或 None（表示随机 G 点）
#         """
#         new_shelfs = set()
#         for shelf_id, goal_id in shelf_goal_pairs:
#             # 避免与当前已经分配或挂起的任务重复
#             if shelf_id in self.assigned_shelfs:
#                 continue
#             if any(sid == shelf_id for (sid, _g) in self.pending_tasks):
#                 continue

#             self.pending_tasks.append((shelf_id, goal_id))
#             new_shelfs.add(shelf_id)

#         # 通知环境：这些货架进入“请求队列”
#         if new_shelfs:
#             self.unwrapped.down_add_request_shelfs(list(new_shelfs))
#             print(f"[RWARETaskManager] External tasks added, shelves={list(new_shelfs)}")

#     def _assign_goal(self):
#         goal_count = len(self.goals)
#         return random.randint(1, goal_count) if goal_count > 0 else None

#     def _best_agent_for_shelf(self, shelf_id: int):
#         """选距离该 shelf 最近的空闲小车"""
#         min_dist = float("inf")
#         best_agent_id = None
#         shelf_x, shelf_y = _shelf_id_to_pos(shelf_id)  # (x, y)

#         for agent_id in self.unassigned_agents:
#             a = self.unwrapped.agents[agent_id - 1]
#             # 环境中是 (x, y)，我们想要 (y, x) 方便和 map 对齐
#             agent_y, agent_x = int(a.y), int(a.x)
#             d = abs(shelf_x - agent_x) + abs(shelf_y - agent_y)
#             if d < min_dist:
#                 min_dist = d
#                 best_agent_id = agent_id
#         return best_agent_id

#     def _assign_task_train(self):
#         """
#         训练模式：
#         - 如果 unassigned_shelfs 为空但还有空闲小车，则从任务池中补充新任务
#         - 为 unassigned_shelfs 分配最近的小车，并规划三阶段路径
#         - 下发 set_shelf_pos / set_goal_pos / set_astar_path
#         - 通知环境 down_add_request_shelfs（训练模式下 request queue 完全由我们控制）
#         """
#         # 如果当前没有待分配的货物，但还有空闲小车，则从任务池补货
#         if not self.unassigned_shelfs and self.unassigned_agents:
#             occupied_shelf_ids = set(self.assigned_shelfs)
#             available_shelf_ids = [sid for sid in self.all_shelf_ids if sid not in occupied_shelf_ids]

#             if not available_shelf_ids:
#                 available_shelf_ids = self.all_shelf_ids

#             num_new = min(len(available_shelf_ids), len(self.unassigned_agents))
#             new_shelfs = random.sample(available_shelf_ids, num_new)
#             self.unassigned_shelfs.extend(new_shelfs)
#             print(f"[RWARETaskManager] [train] Refill tasks, new shelves: {new_shelfs}")

#         aux_shelfs = []

#         for shelf_id in list(self.unassigned_shelfs):
#             if not self.unassigned_agents:
#                 break

#             nearest_agent_id = self._best_agent_for_shelf(shelf_id)
#             if nearest_agent_id is None:
#                 continue

#             self.unassigned_agents.remove(nearest_agent_id)
#             self.assigned_agents.append(nearest_agent_id)

#             aux_goal = self._assign_goal()
#             self.agent_shelf_map[nearest_agent_id] = (shelf_id, aux_goal)

#             # 下发目标货物位置 & 目标点位
#             shelf_pos = _shelf_id_to_pos(shelf_id)  # (x, y)
#             agent_obj = self.unwrapped.agents[nearest_agent_id - 1]
#             agent_obj.set_shelf_pos(shelf_pos)
#             agent_obj.set_goal_pos(self.goals[aux_goal - 1])

#             # 一阶段：从当前 agent 位置到货架
#             start = (int(agent_obj.y), int(agent_obj.x))  # (y, x)
#             shelf_obj = self.unwrapped.shelfs[shelf_id - 1]
#             end = shelf_obj.get_pos()  # (x, y)
#             traj1, _ = self.astar.plan_one_stage(start, (end[1], end[0]))
#             # 第二阶段：从货架到 G
#             start2 = shelf_obj.get_pos()  # (x, y)
#             goal_xy = self.goals[aux_goal - 1]
#             traj2, _ = self.astar.plan_two_stage(
#                 (start2[1], start2[0]), (goal_xy[1], goal_xy[0])
#             )
#             # 第三阶段：从 G 回到货架
#             start3 = goal_xy
#             end3 = shelf_obj.get_pos()
#             traj3, _ = self.astar.plan_two_stage(
#                 (start3[1], start3[0]), (end3[1], end3[0])
#             )

#             agent_obj.set_astar_path((traj1, traj2[1:], traj3[1:]))

#             print(
#                 f"[RWARETaskManager] [train] Assign agent {nearest_agent_id} "
#                 f"-> shelf {shelf_id}, goal {aux_goal}, "
#                 f"traj1_len={len(traj1)}, traj2_len={len(traj2)}, traj3_len={len(traj3)}"
#             )
#             aux_shelfs.append(shelf_id)

#         if aux_shelfs:
#             for shelf_id in aux_shelfs:
#                 if shelf_id in self.unassigned_shelfs:
#                     self.unassigned_shelfs.remove(shelf_id)
#                 if shelf_id not in self.assigned_shelfs:
#                     self.assigned_shelfs.append(shelf_id)

#             self.unwrapped.down_add_request_shelfs(aux_shelfs)
#         else:
#             # 训练模式下一般很少进这里
#             print("[RWARETaskManager] [train] No shelves to assign.")
    
#     def _assign_task_deploy(self):
#         """
#         部署模式：
#         - 不自动生成任务
#         - 从 pending_tasks 中取 (shelf_id, goal_id)，为空闲小车分配任务
#         - 注意：down_add_request_shelfs 在 add_external_tasks 时已经调用过，这里不再调用
#         """
#         if not self.pending_tasks or not self.unassigned_agents:
#             return

#         # 简单策略：按 pending_tasks 的顺序取任务
#         # 对每个任务，用最近的小车来执行
#         requeue = deque()

#         while self.unassigned_agents and self.pending_tasks:
#             shelf_id, goal_id = self.pending_tasks.popleft()

#             # 如果这个货架正在被搬运，跳过，稍后重排
#             if shelf_id in self.assigned_shelfs:
#                 requeue.append((shelf_id, goal_id))
#                 continue

#             nearest_agent_id = self._best_agent_for_shelf(shelf_id)
#             if nearest_agent_id is None:
#                 requeue.append((shelf_id, goal_id))
#                 continue

#             self.unassigned_agents.remove(nearest_agent_id)
#             self.assigned_agents.append(nearest_agent_id)

#             # goal_id 可能为 None，则随机选一个
#             if goal_id is None:
#                 aux_goal = self._assign_goal()
#             else:
#                 aux_goal = int(goal_id)
#             self.agent_shelf_map[nearest_agent_id] = (shelf_id, aux_goal)

#             shelf_pos = _shelf_id_to_pos(shelf_id)  # (x, y)
#             agent_obj = self.unwrapped.agents[nearest_agent_id - 1]
#             agent_obj.set_shelf_pos(shelf_pos)
#             agent_obj.set_goal_pos(self.goals[aux_goal - 1])

#             # 一阶段：从当前 agent 位置到货架
#             start = (int(agent_obj.y), int(agent_obj.x))
#             shelf_obj = self.unwrapped.shelfs[shelf_id - 1]
#             end = shelf_obj.get_pos()
#             traj1, _ = self.astar.plan_one_stage(start, (end[1], end[0]))

#             # 第二阶段：从货架到 G
#             start2 = shelf_obj.get_pos()
#             goal_xy = self.goals[aux_goal - 1]
#             traj2, _ = self.astar.plan_two_stage(
#                 (start2[1], start2[0]), (goal_xy[1], goal_xy[0])
#             )

#             # 第三阶段：从 G 回到货架
#             start3 = goal_xy
#             end3 = shelf_obj.get_pos()
#             traj3, _ = self.astar.plan_two_stage(
#                 (start3[1], start3[0]), (end3[1], end3[0])
#             )

#             agent_obj.set_astar_path((traj1, traj2[1:], traj3[1:]))

#             print(
#                 f"[RWARETaskManager] [deploy] Assign agent {nearest_agent_id} "
#                 f"-> shelf {shelf_id}, goal {aux_goal}, "
#                 f"traj1_len={len(traj1)}, traj2_len={len(traj2)}, traj3_len={len(traj3)}"
#             )

#             if shelf_id not in self.assigned_shelfs:
#                 self.assigned_shelfs.append(shelf_id)

#         # 把没分配出去的任务放回队列
#         while requeue:
#             self.pending_tasks.append(requeue.popleft())

#     def assign_task(self):
#         """对外统一调用：内部根据 train_mode 选择不同逻辑"""
#         if self.train_mode:
#             self._assign_task_train()
#         else:
#             self._assign_task_deploy()

#     def release_task(self, agent_ids):
#         """
#         成功送回货架后释放小车：
#         - agent_shelf_map 中删除
#         - 标记 shelf 已完成
#         - unwrapped.down_remove_request_shelfs 通知环境
#         """
#         aux_shelfs = []
#         for agent_id in agent_ids:
#             if agent_id not in self.agent_shelf_map:
#                 continue
#             shelf_id, _ = self.agent_shelf_map.pop(agent_id)

#             if agent_id in self.assigned_agents:
#                 self.assigned_agents.remove(agent_id)
#             if agent_id not in self.unassigned_agents:
#                 self.unassigned_agents.append(agent_id)

#             if shelf_id in self.assigned_shelfs:
#                 self.assigned_shelfs.remove(shelf_id)
#             if shelf_id not in self.finished_shelfs:
#                 self.finished_shelfs.append(shelf_id)

#             aux_shelfs.append(shelf_id)

#         if aux_shelfs:
#             print(f"[RWARETaskManager] Release shelves {aux_shelfs}, agents {agent_ids}")
#             self.unwrapped.down_remove_request_shelfs(aux_shelfs)

#     def post_step(self, env_info: dict):
#         """
#         每一步 env.step 之后调用：
#         - 根据 info['success_flag_two'] = [bool,...] 判断哪些小车完成第三阶段
#         - 释放这些小车
#         - 再尝试调用 assign_task()（训练模式会无限补任务，部署模式根据 pending_tasks 决定）
#         """
#         flags_two = env_info.get("success_flag_two", None)
#         if flags_two is None:
#             return

#         release_agent_ids = []
#         for idx, flag in enumerate(flags_two):
#             if flag:
#                 release_agent_ids.append(idx + 1)

#         if release_agent_ids:
#             print(f"[RWARETaskManager] Agents finished stage 3: {release_agent_ids}")
#             self.release_task(release_agent_ids)
#             # 再尝试分配新任务（训练=无限任务，部署=看 pending_tasks）
#             self.assign_task()
