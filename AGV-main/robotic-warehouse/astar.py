import heapq
import copy
from typing import List, Tuple, Optional

from rware.custom_map import map_str

Coord = Tuple[int, int]


class Astar():
    def __init__(self, map_str: str, restricted_ports: List[Coord]):
        # 地图
        self.map_str = map_str
        self.grid_in = self.parse_map(map_str)
        self.grid = copy.deepcopy(self.grid_in)

        # 特殊点
        self.restricted_ports = restricted_ports


    # -----------------------
    # 地图与规则相关
    # -----------------------
    def parse_map(self, map_str: str) -> List[List[str]]:
        lines = [line.rstrip() for line in map_str.splitlines() if line.strip()]
        return [list(line) for line in lines]

    def heuristic(self, a: Coord, b: Coord) -> float:
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    def is_walkable(self, ch: str, phase: int) -> bool:
        """phase=1: 可以走货架（x/X）
        phase=2: 不能走货架
        'o' 一律不可通
        """
        if ch == 'o':
            return False
        if phase == 1:
            return ch in {'.', 'x', 'X', 'g'}
        else:
            return ch in {'.', 'g'}


    # -----------------------
    # A*（4邻域）
    # -----------------------
    def astar_4grid(self, start: Coord, goal: Coord, phase: int) -> Optional[List[Coord]]:

        rows, cols = len(self.grid), len(self.grid[0])
        sr, sc = start
        gr, gc = goal

        if not (0 <= sr < rows and 0 <= sc < cols and 0 <= gr < rows and 0 <= gc < cols):
            return None

        # ⭐ 不允许进入 restricted_port
        if start in self.restricted_ports or goal in self.restricted_ports:
            pass  # 在外层处理，不在本函数处理

        INF = float('inf')
        g_score = [[INF]*cols for _ in range(rows)]
        parent = [[None]*cols for _ in range(rows)]
        closed = [[False]*cols for _ in range(rows)]
        open_heap = []
        counter = 0

        g_score[sr][sc] = 0
        heapq.heappush(open_heap,(self.heuristic(start, goal), counter, sr, sc))
        counter += 1

        neighbors = [(-1,0), (1,0), (0,-1), (0,1)]

        while open_heap:
            f, _, r, c = heapq.heappop(open_heap)
            if closed[r][c]: continue
            closed[r][c] = True

            if (r, c) == (gr, gc):
                path = []
                cur = (r, c)
                while cur:
                    path.append(cur)
                    cur = parent[cur[0]][cur[1]]
                return path[::-1]

            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue

                # 不能进入 restricted_ports
                if (nr, nc) in self.restricted_ports:
                    continue
                
                cell = (nr, nc)
                if not self.is_walkable(self.grid[nr][nc], phase) and cell != (gr, gc):
                    continue

                tentative_g = g_score[r][c] + 1
                if tentative_g < g_score[nr][nc]:
                    g_score[nr][nc] = tentative_g
                    parent[nr][nc] = (r, c)
                    heapq.heappush(open_heap,(tentative_g + self.heuristic((nr,nc),goal), counter, nr, nc))
                    counter += 1

        return None

    # -----------------------
    # 辅助：路径 -> 动作 / 时间戳 / 可视化
    # -----------------------
    def path_to_actions(self, path: List[Coord]) -> Optional[List[str]]:
        if path is None: 
            return None
        acts = []
        for (r0, c0), (r1, c1) in zip(path, path[1:]):
            dr, dc = r1 - r0, c1 - c0
            if dr == -1 and dc == 0:
                acts.append('U')
            elif dr == 1 and dc == 0:
                acts.append('D')
            elif dr == 0 and dc == -1:
                acts.append('L')
            elif dr == 0 and dc == 1:
                acts.append('R')
            else:
                acts.append('?')
        return acts

    def path_with_timestamps(self, path: List[Coord], start_time: float = 0.0, step_dt: float = 1.0):
        if path is None:
            return None
        return [(start_time + i * step_dt, coord) for i, coord in enumerate(path)]

    def visualize_paths(self, paths: List[List[Coord]]) -> List[str]:
        disp = [row[:] for row in self.grid]
        for path in paths:
            if not path:
                continue
            for r, c in path:
                if 0 <= r < len(disp) and 0 <= c < len(disp[0]):
                    if disp[r][c] in {'.', 'x', 'X'}:
                        disp[r][c] = '*'
                    # keep 'g' and 'o' as-is
        return [''.join(row) for row in disp]

    # -----------------------
    # 三阶段规划：stage1(start->shelf, allow x/X) -> stage2(shelf->g, forbid x/X) -> stage3(g->start)
    # -----------------------
    
    # 阶段一 去拿货
    def plan_one_stage(self, start: Coord, end: Coord) -> dict:
        # 去货架位置 要求：可以走货架下面
        if start in self.restricted_ports:
            aux_start = (start[0]-1, start[1])  # 向上
        else:
            aux_start = start
        path = self.astar_4grid(aux_start, end, phase=1)
        if path is None:
            return None, None
        if start in self.restricted_ports:
            path = [start] + path
        return path, self.path_to_actions(path)
    
    # 阶段二 去送货
    def plan_two_stage(self, start: Coord, end: Coord) -> dict:
        # 把货架送到goal位置： 要求：不能经过任何货架
        if end in self.restricted_ports:
            aux_end = (end[0]-1, end[1])
        else:
            aux_end = end
        path = self.astar_4grid(start, aux_end, phase=2)
        if path is None:
            return None, None
        if end in self.restricted_ports:
            path = path + [end]
        return path, self.path_to_actions(path)

    # 阶段三 将货架送回
    def plan_three_stage(self, goal: Coord, shelf: Coord) -> Tuple[Optional[List[Coord]], Optional[List[str]]]:
        # 把货架送回 shelf 位置。要求：不能经过任何货架格，但终点可以是货架格。
        # 有货，不能走货架，所以 phase=2
        path = self.astar_4grid(goal, shelf, phase=2)
        return path, self.path_to_actions(path)

    # 阶段四 小车到起始点休息
    def plan_four_stage(self, start: Coord, end: Coord) -> dict:

        if end in self.restricted_ports:
            target = (end[0]-1, end[1])
        else:
            target = end

        path = self.astar_4grid(start, target, phase=1)
        if path is None:
            return None, None
        
        if end in self.restricted_ports:
            path = path + [end]

        return path, self.path_to_actions(path)

def parse_map(map_str):
    """
    解析二维网格地图，返回三类坐标：
    - roads: '.'
    - shelves: 'x'
    - obstacles: 'o'
    """

    roads = []
    shelves = []
    obstacles = []

    # 按行解析，过滤掉空行
    lines = [line for line in map_str.split("\n") if line.strip()]

    for y, line in enumerate(lines):
        for x, ch in enumerate(line):
            if ch == '.':
                roads.append((x, y))
            elif ch == 'x':
                shelves.append((x, y))
            elif ch == 'o':
                obstacles.append((x, y))

    return roads, shelves, obstacles


def test_astar_one_stage():
    # 从每一个小车的起始点，到货物的地点获取路径，如果没有路径的记录下来
    agent_init_pos = [
        (52,18),(52,17),(52,15),(52,14),(52,12),(52,11),
        (52,9),(52,8),(52,6),(52,5),(52,3),(52,2)
    ]
    # map_str 中 ‘X' 表示货物的货架位置
    _, shelf_init_pos, _= parse_map(map_str)
    astart = Astar(map_str, agent_init_pos)
    unarrival_shelfs = []
    for ap in agent_init_pos:
        for sp in shelf_init_pos:
            print("小车：", ap, "货架：", sp)
            path, actions = astart.plan_one_stage(ap, (sp[1], sp[0]))
            if path is None:
                unarrival_shelfs.append(sp)
    print("one stage 不可达的货架：", unarrival_shelfs, "lenghth:", len(unarrival_shelfs))

def test_astar_two_stage():
    goals = [(7, 55), (13, 54), (16, 54)]
    agent_init_pos = [
        (52,18),(52,17),(52,15),(52,14),(52,12),(52,11),
        (52,9),(52,8),(52,6),(52,5),(52,3),(52,2)
    ]
    _, shelf_init_pos, _= parse_map(map_str)
    astart = Astar(map_str, agent_init_pos)
    # 从所有的货架送回goals，测试路径是否存在
    unarrival_shelfs = []
    for goal in goals:
        for sp in shelf_init_pos:
            print("货架：", sp, "目标：", goal)
            path, actions = astart.plan_two_stage((sp[1], sp[0]), (goal[1], goal[0]))
            if path is None:
                unarrival_shelfs.append(sp)
    print("two stage 不可达的货架：", unarrival_shelfs, "lenghth:", len(unarrival_shelfs))

def test_astar_three_stage():
    goals = [(7, 55), (13, 54), (16, 54)]
    _, shelf_init_pos, _= parse_map(map_str)
    agent_init_pos = [
        (52,18),(52,17),(52,15),(52,14),(52,12),(52,11),
        (52,9),(52,8),(52,6),(52,5),(52,3),(52,2)
    ]
    astart = Astar(map_str, agent_init_pos)
    # 从goals到货架，测试路径是否存在
    unarrival_shelfs = []
    for goal in goals:
        for sp in shelf_init_pos:
            print("目标：", goal, "货架：", sp)
            path, actions = astart.plan_three_stage((goal[1], goal[0]), (sp[1], sp[0]))
            if path is None:
                unarrival_shelfs.append(sp)
    print("three stage 不可达的货架：", unarrival_shelfs, "lenghth:", len(unarrival_shelfs))

def test_astar_four_stage():
    agent_init_pos = [
        (52,18),(52,17),(52,15),(52,14),(52,12),(52,11),
        (52,9),(52,8),(52,6),(52,5),(52,3),(52,2)
    ]
    _, shelf_init_pos, _= parse_map(map_str)
    astart = Astar(map_str, agent_init_pos)
    # 从货架到休息处，测试路径是否存在
    unarrival_shelfs = []
    for ap in agent_init_pos:
        for sp in shelf_init_pos:
            print("货架：", sp, "初始位置", ap)
            path, actions = astart.plan_four_stage((sp[1], sp[0]), ap)
            if path is None:
                unarrival_shelfs.append(sp)
    print("four stage 不可达的货架：", unarrival_shelfs, "lenghth:", len(unarrival_shelfs))

# -----------------------
# demo 使用示例（把 start/shelf/g 换成你的指定点）
# -----------------------
if __name__ == "__main__":
    # test_astar_one_stage()
    # test_astar_two_stage()
    # test_astar_three_stage()
    # test_astar_four_stage()
    exit()
    # 小车的休息区，上方通行，左右都不通行
    restricted_ports = [
        (52,18),(52,17),(52,15),(52,14),(52,12),(52,11),
        (52,9),(52,8),(52,6),(52,5),(52,3),(52,2)
    ]

    astart = Astar(map_str, restricted_ports)
    count_steps = 0

    # 示例：你可以替换为你指定的点（注意：代码使用 0-based）
    start = (52,2)          # 起点（必须为上面列表之一）
    shelf_point = (20, 2)   # 阶段1目标（货架点）
    g_point = (54, 13)      # 阶段2目标（g点，通常地图已有 'g'）
    path = []

    path1, actions1 = astart.plan_one_stage(start, shelf_point)
    timestamps1 = astart.path_with_timestamps(path1, 0.0, 1.0)
    count_steps += len(path1) if path1 else 0

    path2, actions2 = astart.plan_two_stage(shelf_point, g_point)
    timestamps2 = astart.path_with_timestamps(path2, count_steps, 1.0)
    count_steps += len(path2) if path2 else 0

    path3, actions3 = astart.plan_three_stage(g_point, shelf_point)
    timestamps3 = astart.path_with_timestamps(path3, count_steps, 1.0)
    count_steps += len(path3) if path3 else 0
    path.append(path3)

    path4, actions4 = astart.plan_four_stage(start, shelf_point)
    timestamps4 = astart.path_with_timestamps(path4, count_steps, 1.0)
    count_steps += len(path4) if path4 else 0
    path.append(path4)
    
    paths_for_vis = [p for p in path if p]
    vis_lines = astart.visualize_paths(paths_for_vis)

    print("=== stage1 path ===")
    print(path1)
    print("actions1:", actions1)
    print("timestamps1:", timestamps1)

    print("\n=== stage2 path ===")
    print(path2)
    print("actions2:", actions2)
    print("timestamps2:", timestamps2)

    print("\n=== stage3 path ===")
    print(path3)
    print("actions3:", actions3)
    print("timestamps3:", timestamps3)

    print("\n=== ASCII map with paths ( '*' marks path ) ===")
    for line in vis_lines:
        print(line)
