# Based on: https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/main/vmas/interactive_rendering.py
"""
Use this script to interactively play RWARE

You can control the interaction with the following keys:
- Up Arrow keys: move current agent forward
- Left/ Right Arrow keys: rotate current agent left/ right
- P/ L: pickup/ drop shelf
- SPACE: do nothing
- TAB: change the current agent
- R: reset the environment
- H: show help
- D: display agent info (per step)
- ESC: exit
"""
from argparse import ArgumentParser
import warnings
import random
import threading
import time

from collections import deque

import numpy as np
import gymnasium as gym

from rware.warehouse import Action
from rware.warehouse import Direction
from rware.custom_map import map_str
from astar import Astar

def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "--env",
        type=str,
        default="r-bsd_hik-1agnormal-v2",
        help="Environment to use",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=500,
        help="Maximum number of steps per episode",
    )
    parser.add_argument(
        "--display_info",
        default=True,
        action="store_true",
        help="Display agent info per step",
    )
    return parser.parse_args()

# 统计货物总数
def count_vaild_shelfs_id():
    # 处理地图字符串，去除首尾空行并按行分割
    lines = [line.rstrip('\n') for line in map_str.strip().split('\n')]
    
    # 收集所有货物的坐标，按行优先顺序
    count = 0
    for y, line in enumerate(lines):
        for x, char in enumerate(line):
            if char.lower() == 'x':  # 同时处理大小写x
                count += 1
    return count


def shelf_id_to_pos(shelf_id):
    # 处理地图字符串，去除首尾空行并按行分割
    lines = [line.rstrip('\n') for line in map_str.strip().split('\n')]
    
    # 收集所有货物的坐标，按行优先顺序
    cargo_coords = []
    for y, line in enumerate(lines):
        for x, char in enumerate(line):
            if char.lower() == 'x':  # 同时处理大小写x
                cargo_coords.append((x, y))
    
    # 检查id是否有效
    shelf_id -= 1
    if shelf_id < 0 or shelf_id >= len(cargo_coords):
        raise ValueError(f"Invalid id: {shelf_id}. Valid range is 0 to {len(cargo_coords)-1}")
    
    return cargo_coords[shelf_id]

class Agent:
    def __init__(self, id, x, y):
        self.id = id
        self.x = x
        self.y = y
        self.assign_shelf_id = None
        self.dir = None
    
    def assign_shelf(self, shelf_id):
        self.assign_shelf_id = shelf_id
    
    def unassign_shelf(self):
        self.assign_shelf_id = None
    
    def get_shelf_id(self):
        return self.assign_shelf_id

    def set_pos(self, x, y):
        self.x = x
        self.y = y
    
    def get_pos(self):
        return self.x, self.y

    def get_dir(self):
        return self.dir
    
    def set_dir(self, dir):
        self.dir = dir



class InteractiveRWAREEnv:
    """Use this script to interactively play RWARE"""

    def __init__(
        self,
        env: str,
        max_steps,
        display_info: bool = True,
    ):
        self.env = gym.make(env, render_mode="human", max_steps=max_steps)
        self.n_agents = self.env.unwrapped.n_agents
        self.running = True
        self.current_agent_indexs = [0]
        self.current_action = None

        self.t = 0
        self.ep_returns = np.zeros(self.n_agents)
        self.reset = False

        self.display_info = display_info

        # 增加小车与货物的映射,agend.id : shelf.id
        # 小车的初始点位：[(52, 2), (52, 3), (52, 5), (52, 6), (52, 8), (52, 9), (52, 11), (52, 12), (52, 14), (52, 15), (52, 17), (52, 18)] (y, x)
        
        self.init_agent_pos = [(52, 2), (52, 3), (52, 5), (52, 6), (52, 8), (52, 9), (52, 11), (52, 12), (52, 14), (52, 15), (52, 17), (52, 18)] # (y, x)

        self.astar = Astar(map_str, self.init_agent_pos)

        self.agents = [Agent(i+1, *self.init_agent_pos[i]) for i in range(self.n_agents)] 
        options = {
            "request_queue_index": [1],
            "agent_pos": self.init_agent_pos[: self.n_agents]
        }
        # 目标点位G (54, 16), (54, 13), (55, 7)
        self.goals = [(7, 55), (13, 54), (16, 54)] # (x, y)
        self.env.unwrapped.goals = self.goals # 传入目标点位，不再通过字符串设置目标点

        obss, _ = self.env.reset(options=options)
        self.env.render()
        self.env.unwrapped.renderer.window.on_key_press = self._key_press

        if self.display_info:
            self._display_info(obss, [0] * self.n_agents, False)

        # 货物id列表, 货物的id, 都从1开始
        self.unassigned_shelfs = list(range(count_vaild_shelfs_id()))[-3:]
        self.unassigned_shelfs = [i+1 for i in self.unassigned_shelfs]
        print(self.unassigned_shelfs)
        self.assigned_shelfs = []
        self.finished_shelfs = []

        # 空闲的车辆
        self.unassigned_agents = [i+1 for i in range(self.n_agents)]
        self.assigned_agents = []
        
        self.agent_shelf_map = {}

        # 小车的行动轨迹, 网格的xy坐标
        self.agent_trajectory: Dict[int, Deque[Tuple[int, int]]] = {}
        # 如果想直接按照行为序列控制小车，把下面这个agent_trajectory注释掉即可
        # 注意：self.n_agents 长度
        # self.agent_trajectory = {
        #     1: deque([(51, 2), (50, 2), (49, 2), (50, 2), (50, 3), (50, 4), (50, 5), (50, 4), (49, 4)]),
        #     # 2: deque([(51, 3), (50, 3)])
        # }

        # 安排小车的动作序列自动执行，无需键盘控制，id->actions 
        # NOOP = 0
        # FORWARD = 1
        # LEFT = 2
        # RIGHT = 3
        # TOGGLE_LOAD = 4
        self.agent_action_seq: Dict[int, Deque[Action]] = {}
        # 注意：self.n_agents 长度
        # self.agent_action_seq = {
        #     1: deque([1, 2, 3, 1, 2, 3, 1,1,1,1,1,1,1,1,1,1,1,1,1,1]),
        #     # 2: deque([1, 2, 3, 1, 2, 3])
        # }

        # 通过自动执行动作序列，已经放到了通过键盘 S 键控制开始自动执行动作序列（请看_key_press方法）
        # run_thread = threading.Thread(target=self._run, daemon=True)
        # run_thread.start()
        # 初始分配任务
        self.sync_agents()
        self.assign_task()
        

        self._cycle()

    def _help(self):
        print("Use the up arrow key to move the current agent forward")
        print("Use the left/ right arrow keys to rotate the current agent left/ right")
        print("Press P or L to pickup/ drop shelf")
        print("Use the SPACE key to do nothing")
        print("Press TAB to change the current agent")
        print("Press R to reset the environment")
        print("Press H to show help")
        print("Press D to display agent info")
        print("Press ESC to exit")
        print()

    def _format_pos(self, pos):
        return f"row {pos[0] + 1}, col {pos[1] + 1}"

    def _get_current_agent_info(self):
        agent_str = ""
        for current_agent_index in self.current_agent_indexs:
            agent_carrying = self.env.unwrapped.agents[current_agent_index].carrying_shelf
            agent_x = self.env.unwrapped.agents[current_agent_index].x
            agent_y = self.env.unwrapped.agents[current_agent_index].y
            agent_str += f"Agent {current_agent_index} (at row {agent_y}, col {agent_x}"
            if agent_carrying:
                agent_str += ", carrying shelf)"
            else:
                agent_str += ")"
        return agent_str
        

    def _display_info(self, obss, rews, done):
        print(f"Step {self.t}:")
        print(f"\tSelected: {self._get_current_agent_info()}")
        for current_agent_index in self.current_agent_indexs:
            print(f"\tObs: {obss[current_agent_index]} {len(obss[current_agent_index])}")
            print(f"\tRew: {rews[current_agent_index], 3}")
        print(f"\tDone: {done}")
        print()

    def _increment_current_agent_index(self, index: int):
        index += 1
        if index == self.n_agents:
            index = 0
        return index

    def _key_press(self, k, mod):
        from pyglet.window import key

        if k == key.LEFT:
            self.current_action = {1: Action.LEFT}
        elif k == key.RIGHT:
            self.current_action = {1: Action.RIGHT}
        elif k == key.UP:
            self.current_action = {1: Action.FORWARD}
        elif k == key.P or k == key.L:
            self.current_action = {1: Action.TOGGLE_LOAD}
        elif k == key.SPACE:
            self.current_action = {1: Action.NOOP}
        elif k == key.TAB:
            self.current_action = None
            # self.current_agent_index = self._increment_current_agent_index(
            #     self.current_agent_index
            # )
            if self.display_info:
                print(f"Now selected: {self._get_current_agent_info()}")
        elif k == key.R:
            self.current_action = None
            self.reset = True
        elif k == key.H:
            self.current_action = None
            self._help()
        elif k == key.D:
            self.current_action = None
            self.display_info = not self.display_info
        elif k == key.ESCAPE:
            self.running = False
        elif k == key.S:
            run_thread = threading.Thread(target=self._run, daemon=True)
            run_thread.start()
        else:
            self.current_action = None
            warnings.warn(f"Key {k} not recognized")

    def assign_goal(self):
        goal_count = len(self.goals)
        return random.randint(1, goal_count) if goal_count > 0 else None

    # 计算距离货物最近的小车
    def best_agent(self, shelf_id):
        min_distance = float('inf')
        best_agent_id = None
        shelf_x, shelf_y = shelf_id_to_pos(shelf_id)
        for agent_id in self.unassigned_agents:
            agent_x, agent_y = self.agents[agent_id-1].get_pos()
            if abs(shelf_x-agent_x) + abs(shelf_y-agent_y) < min_distance:
                min_distance = abs(shelf_x-agent_x) + abs(shelf_y-agent_y)
                best_agent_id = agent_id
        return best_agent_id
        
                            
                        
    def assign_task(self):

        # 给空闲的小车分配货物，按照最近距离分配
        aux_shelfs = []
        for shelf_id in self.unassigned_shelfs:
            # 查看是否有小车空闲
            if len(self.unassigned_agents) > 0:
                # 寻找距离最近的小车
                nearest_agent_id = self.best_agent(shelf_id)
                self.unassigned_agents.remove(nearest_agent_id)
                self.assigned_agents.append(nearest_agent_id)
                aux_goal = self.assign_goal()
                self.agent_shelf_map[nearest_agent_id] = (shelf_id, aux_goal)
                
                # 下发给环境
                self.env.unwrapped.agents[nearest_agent_id-1].set_shelf_pos(shelf_id_to_pos(shelf_id))
                self.env.unwrapped.agents[nearest_agent_id-1].set_goal_pos(self.goals[aux_goal-1])

                aux_shelfs.append(shelf_id)
                print(f"Assigned agent {nearest_agent_id} to shelf {shelf_id}, goals is {aux_goal}")

                print(f"agent_id: {nearest_agent_id} one stage is start{self.agents[nearest_agent_id-1].x, self.agents[nearest_agent_id-1].y} to shelf_id: {shelf_id} : {self.env.unwrapped.shelfs[shelf_id-1].x, self.env.unwrapped.shelfs[shelf_id-1].y}")
                print(f"agent_id: {nearest_agent_id} two stage is start{self.env.unwrapped.shelfs[shelf_id-1].x, self.env.unwrapped.shelfs[shelf_id-1].y} to goal{self.goals[aux_goal-1]}")
                print(f"agent_id: {nearest_agent_id} three stage is start goal{self.goals[aux_goal-1]} to {self.env.unwrapped.shelfs[shelf_id-1].x, self.env.unwrapped.shelfs[shelf_id-1].y}")


                # 一阶段任务 从当前位置到货架
                start = self.agents[nearest_agent_id-1].get_pos()
                end = self.env.unwrapped.shelfs[shelf_id-1].get_pos()
                traj1, _ = self.astar.plan_one_stage(start, (end[1], end[0]))
                print(f"agent_id: {nearest_agent_id} one stage is {traj1}")
                # 第二阶段任务 从货架到goal
                start = self.env.unwrapped.shelfs[shelf_id-1].get_pos()
                end = self.goals[aux_goal-1]
                traj2, _ = self.astar.plan_two_stage((start[1], start[0]), (end[1], end[0]))
                print(f"agent_id: {nearest_agent_id} two stage is {traj2}")
                # 第三阶段任务 从goal到货架
                start = self.goals[aux_goal-1]
                end = self.env.unwrapped.shelfs[shelf_id-1].get_pos()
                traj3, _ = self.astar.plan_two_stage((start[1], start[0]), (end[1], end[0]))
                print(f"agent_id: {nearest_agent_id} three stage is {traj3}")

                # 加入到小车的轨迹序列中
                # self.agent_trajectory[nearest_agent_id] = traj1 +[(-1,-1)]+ traj2[1:] + traj3[1:] +[(-1,-1)]
                self.agent_trajectory[nearest_agent_id] = traj1 + traj2[1:] + traj3[1:]
                # 下发给小车
                self.env.unwrapped.agents[nearest_agent_id-1].set_astar_path((traj1, traj2[1:], traj3[1:]))
                print(f"agent_id: {nearest_agent_id} trajectory is {self.agent_trajectory[nearest_agent_id]}")

                
        if len(aux_shelfs) <= 0:
            print("没有新的货物需要运输, 回到起始点休息")
            # 查看没有任务的小车id
            agent_ids = self.unassigned_agents
            for agent_id in agent_ids:
                # 获取小车的原始位置
                init_pos = self.init_agent_pos[agent_id-1]
                traj4, _ = self.astar.plan_four_stage(self.agents[agent_id-1].get_pos(), init_pos)
                self.agent_trajectory[agent_id] = traj4
                self.env.unwrapped.agents[agent_id-1].set_four_stage_path(traj4)
            
        for shelf_id in aux_shelfs:
            self.unassigned_shelfs.remove(shelf_id)
            self.assigned_shelfs.append(shelf_id)

        for agent_id, trajs in self.agent_trajectory.items():
            self.update_agent_action_seq(agent_id, trajs)
        # 下发到地图，被锁住货物
        self.env.unwrapped.down_add_request_shelfs(aux_shelfs)
    
    # 释放小车和货架
    def release_task(self, agent_ids):
        aux_shelfs = []
        for agent_id in agent_ids:
            shelf_id, _ = self.agent_shelf_map[agent_id]
            self.unassigned_agents.append(agent_id)
            self.assigned_agents.remove(agent_id)
            self.assigned_shelfs.remove(shelf_id)
            self.agent_shelf_map.pop(agent_id)
            aux_shelfs.append(shelf_id)
        # 下发到设备中
        self.env.unwrapped.down_remove_request_shelfs(aux_shelfs)

    # 同步小车的位置
    def sync_agents(self):
        for agent in self.agents:
            agent.set_pos(int(self.env.unwrapped.agents[agent.id-1].y), int(self.env.unwrapped.agents[agent.id-1].x))
            agent.set_dir(self.env.unwrapped.agents[agent.id-1].get_dir())
            print("agent.id: ", agent.id, "pos: ", agent.get_pos())

    def action_generator(self):
        while True:
            batch = []

            # 遍历所有小车，如果动作序列不空，就取第一个
            for agent_id, actions in self.agent_action_seq.items():
                if actions:
                    batch.append((agent_id, actions.popleft()))

            # 如果此次 batch 没内容 → 全部小车都没动作了
            if not batch:
                yield None
            else:
                yield batch

    # 判断B点在A点的 上下左右 的位置
    def point2dir(self, pointA, pointB):
        if pointA[1] == pointB[1]: # x 相同
            if pointA[0] < pointB[0]:
                return Direction.DOWN
            elif pointA[0] > pointB[0]:
                return Direction.UP
            else:
                return None
        elif pointA[0] == pointB[0]:
            if pointA[1] < pointB[1]:
                return Direction.RIGHT
            elif pointA[1] > pointB[1]:
                return Direction.LEFT
            else:
                return None
        else:
            print("point2dir: pointA and pointB not in same line")
            return None
    
    def dir2action(self, curdir, nextdir) -> list:
        # 0: Action.NOOP,
        # 1: Action.FORWARD,
        # 2: Action.LEFT,
        # 3: Action.RIGHT,
        # 4: Action.TOGGLE_LOAD
        if curdir == nextdir:
            # 说明当前小车的方向 与 要去的下一个点的方向一直
            return [1]
        else: # 不相等判断
            # 先判断相邻的方向, 且 下一个方向在当前方向的左侧，则左转
            if (curdir == Direction.UP and nextdir == Direction.LEFT) or (curdir == Direction.LEFT and nextdir == Direction.DOWN) or (curdir == Direction.DOWN and nextdir == Direction.RIGHT) or (curdir == Direction.RIGHT and nextdir == Direction.UP):
                return [2, 1]
            # 判断相邻的方向, 且 下一个方向在当前方向的右侧，则右转
            elif (curdir == Direction.UP and nextdir == Direction.RIGHT) or (curdir == Direction.RIGHT and nextdir == Direction.DOWN) or (curdir == Direction.DOWN and nextdir == Direction.LEFT) or (curdir == Direction.LEFT and nextdir == Direction.UP):
                return [3, 1]
            # 方向相反
            elif (curdir == Direction.UP and nextdir == Direction.DOWN) or (curdir == Direction.DOWN and nextdir == Direction.UP) or (curdir == Direction.LEFT and nextdir == Direction.RIGHT) or (curdir == Direction.RIGHT and nextdir == Direction.LEFT):
                return [2, 2, 1]
            else:
                return [0] # 什么都不做
    # UP = 0
    # DOWN = 1
    # LEFT = 2
    # RIGHT = 3
    def traj2action(self, curdir, trajs): # 单个智能体的轨迹变化
        act = []
        if len(trajs) > 1: # 至少两个点才有行动
            for i in range(len(trajs)-1):
                x_cur, y_cur = trajs[i]
                x_next, y_next = trajs[i+1]
                if x_next == -1 and y_next == -1: # 表示此时的动作应该是举起或者放下货物
                    act.append(4)
                    continue
                if x_cur == -1 and y_cur == -1:
                    x_cur, y_cur = trajs[i-1]
                direction = self.point2dir((x_cur, y_cur), (x_next, y_next))
                # 根据下一个点的方向与当前的方向判断，从而生成动作
                if direction:
                    for a in self.dir2action(curdir, direction):
                        act.append(a)
                curdir = direction
        return act

    def action2Act(self, actions):
        action_map = {
            0: Action.NOOP,
            1: Action.FORWARD,
            2: Action.LEFT,
            3: Action.RIGHT
        }
        act = {agent_id: action_map.get(action, None) for agent_id, action in actions}
        return act

    def update_agent_action_seq(self, agent_id, trajs):
        self.agent_action_seq[agent_id] = deque(self.traj2action(self.agents[agent_id-1].get_dir(), trajs))
            

    def _run(self): # 决定程序运行
        # 控制小车行动
        time.sleep(3) # 等待渲染成功

        # 执行动作
        gen = self.action_generator()
        while True:
            batch = next(gen)     # 永远不会抛 StopIteration
            print("batch: ", batch)
            if batch is None:
                self.current_action = None
                break
            # 重新选择当前的智能体
            self.current_agent_indexs = []
            for agent_id, action in batch:
                self.current_agent_indexs.append(agent_id-1)

            self.current_action = self.action2Act(batch)
            print("current_action: ", self.current_action)
            time.sleep(0.3) # 演示时小车的移动速度
        

        # 过1分钟退出程序
        self.running = False

    def _cycle(self):
        while self.running:
            if self.reset:
                if self.display_info:
                    print(f"Finished episode with episodic returns: {[round(ret, 3) for ret in self.ep_returns]}")
                    print()
                obss, _ = self.env.reset()

                self.reset = False
                self.ep_returns = np.zeros(self.n_agents)
                self.t = 0

                if self.display_info:
                    self._display_info(obss, [0] * self.n_agents, False)

            if self.current_action is not None:
                actions = [Action.NOOP] * self.n_agents
                for agent_id, action in self.current_action.items():
                    actions[agent_id - 1] = action
                # 传递给地图，小车的目标货物id和G点id
                self.env.unwrapped.agent_shelf_map = self.agent_shelf_map

                obss, rews, done, trunc, info = self.env.step([act.value for act in actions])

                print("agent_one:", info['success_flag_one'])
                print("agent_two:", info['success_flag_two'])
                for current_agent_index in self.current_agent_indexs:
                    if self.agent_shelf_map.get(current_agent_index+1, None):
                        print(f"agent-{current_agent_index+1} goal is {self.agent_shelf_map[current_agent_index+1]}")
                release_agents_ids = []
                for agent_index, flag in enumerate(info['success_flag_two']):
                    if flag:
                        print(f"送到成功, 释放小车{agent_index+1}")
                        release_agents_ids.append(agent_index+1)
                self.sync_agents()
                if len(release_agents_ids) > 0:
                    self.release_task(release_agents_ids)
                    self.assign_task()
                self.ep_returns += np.array(rews)
                self.t += 1

                if self.display_info:
                    self._display_info(obss, rews, done or trunc)

                if done or trunc:
                    self.reset = True

                self.current_action = None
            self.env.render()
        self.env.close()



if __name__ == "__main__":
    args = parse_args()
    InteractiveRWAREEnv(env=args.env, max_steps=args.max_steps, display_info=args.display_info)
