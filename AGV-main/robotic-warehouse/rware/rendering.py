"""
2D rendering of the Robotic's Warehouse
environment using pyglet
"""

import math
import os
import sys

from gymnasium import error
import numpy as np
import six

from rware.warehouse import Direction

if "Apple" in sys.version:
    if "DYLD_FALLBACK_LIBRARY_PATH" in os.environ:
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] += ":/usr/lib"
        # (JDS 2016/04/15): avoid bug on Anaconda 2.3.0 / Yosemite


try:
    import pyglet
except ImportError:
    raise ImportError(
        """
    Cannot import pyglet.
    HINT: you can install pyglet directly via 'pip install pyglet'.
    But if you really just want to install all Gym dependencies and not have to think about it,
    'pip install -e .[all]' or 'pip install gym[all]' will do it.
    """
    )

try:
    from pyglet.gl import *
except ImportError:
    raise ImportError(
        """
    Error occured while running `from pyglet.gl import *`
    HINT: make sure you have OpenGL install. On Ubuntu, you can run 'apt-get install python-opengl'.
    If you're running on a server, you may need a virtual frame buffer; something like this should work:
    'xvfb-run -s \"-screen 0 1400x900x24\" python <your_script.py>'
    """
    )


RAD2DEG = 57.29577951308232
# # Define some colors
_BLACK = (0, 0, 0)
_WHITE = (255, 255, 255)
_GREEN = (0, 255, 0)
_RED = (255, 0, 0)
_ORANGE = (255, 165, 0)
_DARKORANGE = (255, 140, 0)
_DARKSLATEBLUE = (72, 61, 139)
_TEAL = (0, 128, 128)

_BACKGROUND_COLOR = _WHITE
_GRID_COLOR = _BLACK
_SHELF_COLOR = _DARKSLATEBLUE
_SHELF_REQ_COLOR = _TEAL
_AGENT_COLOR = _DARKORANGE
_AGENT_LOADED_COLOR = _RED
_AGENT_DIR_COLOR = _BLACK
_GOAL_COLOR = (60, 60, 60)
_SHELF_PADDING = 1


def get_display(spec):
    """Convert a display specification (such as :0) into an actual Display
    object.
    Pyglet only supports multiple Displays on Linux.
    """
    if spec is None:
        return None
    elif isinstance(spec, six.string_types):
        return pyglet.canvas.Display(spec)
    else:
        raise error.Error(
            "Invalid display specification: {}. (Must be a string like :0 or None.)".format(
                spec
            )
        )


class Viewer(object):
    def __init__(self, world_size, scale=None):
        display = get_display(None)
        self.rows, self.cols = world_size

        # self.grid_size = 45 # 1200/60
        # self.icon_size = 20
####################可视化视角缩放############################################
        MAX_WIDTH = 1200
        MAX_HEIGHT = 900
        # 如果没有指定 scale，则根据地图自动缩放 #
        if scale is None:
            scale_x = MAX_WIDTH / self.cols
            scale_y = MAX_HEIGHT / self.rows
            self.grid_size = int(min(scale_x, scale_y)) - 1
            self.grid_size = max(self.grid_size, 4)  # 防止太小
        else:
            self.grid_size = int(scale) # 传入了15
        self.icon_size = max(4, self.grid_size // 2)
########################可视化缩放#############################################

        self.width = 1 + self.cols * (self.grid_size + 1)
        self.height = 2 + self.rows * (self.grid_size + 1)
        self.window = pyglet.window.Window(
            width=self.height, height=self.width, display=display
        )
        self.window.on_close = self.window_closed_by_user
        self.isopen = True

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def close(self):
        self.window.close()

    def window_closed_by_user(self):
        self.isopen = False
        exit()

    def set_bounds(self, left, right, bottom, top):
        assert right > left and top > bottom
        scalex = self.width / (right - left)
        scaley = self.height / (top - bottom)
        self.transform = Transform(
            translation=(-left * scalex, -bottom * scaley), scale=(scalex, scaley)
        )

    def render(self, env, return_rgb_array=False):
        glClearColor(*_BACKGROUND_COLOR, 0)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()

         # === 新增：整体旋转90度 ===
        glPushMatrix()
        glTranslatef(0, self.width, 0)  # 平移窗口宽度，旋转中心到右边缘
        glRotatef(-90, 0, 0, 1)          # 绕Z轴顺时针旋转90度
        # ===========================

        self._draw_grid()
        self._draw_goals(env)
        self._draw_shelfs(env)
        self._draw_fence(env)
        ##########引入障碍物#################
        self._draw_obstacles(env)
        ############引入障碍物end##############
        self._draw_agents(env)

        glPopMatrix()  # 恢复坐标系

        if return_rgb_array:
            buffer = pyglet.image.get_buffer_manager().get_color_buffer()
            image_data = buffer.get_image_data()
            arr = np.frombuffer(image_data.get_data(), dtype=np.uint8)
            arr = arr.reshape(buffer.height, buffer.width, 4)
            arr = arr[::-1, :, 0:3]
        self.window.flip()
        return arr if return_rgb_array else self.isopen

    def _draw_grid(self):
        batch = pyglet.graphics.Batch()
        # HORIZONTAL LINES
        for r in range(self.rows + 1):
            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        0,  # LEFT X
                        (self.grid_size + 1) * r + 1,  # Y
                        (self.grid_size + 1) * self.cols,  # RIGHT X
                        (self.grid_size + 1) * r + 1,  # Y
                    ),
                ),
                ("c3B", (*_GRID_COLOR, *_GRID_COLOR)),
            )

        # VERTICAL LINES
        for c in range(self.cols + 1):
            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * c + 1,  # X
                        0,  # BOTTOM Y
                        (self.grid_size + 1) * c + 1,  # X
                        (self.grid_size + 1) * self.rows,  # TOP Y
                    ),
                ),
                ("c3B", (*_GRID_COLOR, *_GRID_COLOR)),
            )
        batch.draw()
        
    
    def _draw_fence(self, env):
        batch = pyglet.graphics.Batch()
        thickness = 2  # 线条宽度（像素）

        for i, (x, y) in enumerate(env.fence_index):
            x, y = x, self.rows - y - 1
            edges = ["bottom", "left", "right"]
            gx = (self.grid_size + 1) * x + 1
            gy = (self.grid_size + 1) * y + 1
            for edge in edges:

                if edge == "bottom":
                    x1, y1 = gx, gy
                    x2, y2 = gx + self.grid_size, gy + thickness
                elif edge == "top":
                    x1, y1 = gx, gy + self.grid_size - thickness
                    x2, y2 = gx + self.grid_size, gy + self.grid_size
                elif edge == "left":
                    x1, y1 = gx, gy
                    x2, y2 = gx + thickness, gy + self.grid_size
                elif edge == "right":
                    x1, y1 = gx + self.grid_size - thickness, gy
                    x2, y2 = gx + self.grid_size, gy + self.grid_size
                else:
                    continue

                batch.add(
                    4,
                    gl.GL_QUADS,
                    None,
                    ("v2f", (x1, y1, x2, y1, x2, y2, x1, y2)),
                    ("c3B", (0, 0, 0) * 4),
                )

        batch.draw()


##################引入障碍物#############################################################
    def _draw_obstacles(self, env):
        batch = pyglet.graphics.Batch()  # 批量绘制容器，优化渲染效率
        _OBSTACLE_COLOR = (100, 100, 100)  # 障碍物颜色（灰色）
        _OBSTACLE_PADDING = 1  # 与网格边缘的间隙，和货架保持一致

        for obstacle in env.obstacles:
            # 获取障碍物的网格坐标
            x, y = obstacle.x, obstacle.y
            # x, y = obstacle
            # 转换 y 坐标（pyglet 渲染原点在左下角，需翻转）
            y = self.rows - y - 1

            # 计算障碍物四边形的四个顶点坐标（与货架绘制逻辑对齐）
            # TL: 左上角, TR: 右上角, BR: 右下角, BL: 左下角
            batch.add(
                4,  # 4个顶点（四边形）
                gl.GL_QUADS,  # 绘制四边形
                None,
                (
                    "v2f",  # 顶点坐标（2D float）
                    (
                        # 左上角 X: 网格左边界 + 内边距
                        (self.grid_size + 1) * x + _OBSTACLE_PADDING + 1,
                        # 左上角 Y: 网格上边界 + 内边距
                        (self.grid_size + 1) * y + _OBSTACLE_PADDING + 1,
                        # 右上角 X: 网格右边界 - 内边距
                        (self.grid_size + 1) * (x + 1) - _OBSTACLE_PADDING,
                        # 右上角 Y: 同左上角 Y
                        (self.grid_size + 1) * y + _OBSTACLE_PADDING + 1,
                        # 右下角 X: 同右上角 X
                        (self.grid_size + 1) * (x + 1) - _OBSTACLE_PADDING,
                        # 右下角 Y: 网格下边界 - 内边距
                        (self.grid_size + 1) * (y + 1) - _OBSTACLE_PADDING,
                        # 左下角 X: 同左上角 X
                        (self.grid_size + 1) * x + _OBSTACLE_PADDING + 1,
                        # 左下角 Y: 同右下角 Y
                        (self.grid_size + 1) * (y + 1) - _OBSTACLE_PADDING,
                    ),
                ),
                # 颜色：4个顶点都使用障碍物颜色（每个顶点3个字节的RGB值）
                ("c3B", 4 * _OBSTACLE_COLOR),
            )

        # 执行批量绘制
        batch.draw()

###################引入障碍物##########################################################################################

    def _draw_shelfs(self, env):
        batch = pyglet.graphics.Batch()

        for shelf in env.shelfs:
            x, y = shelf.x, shelf.y
            y = self.rows - y - 1  # pyglet rendering is reversed
            shelf_color = (
                _SHELF_REQ_COLOR if shelf in env.request_queue else _SHELF_COLOR
            )

            batch.add(
                4,
                gl.GL_QUADS,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * x + _SHELF_PADDING + 1,  # TL - X
                        (self.grid_size + 1) * y + _SHELF_PADDING + 1,  # TL - Y
                        (self.grid_size + 1) * (x + 1) - _SHELF_PADDING,  # TR - X
                        (self.grid_size + 1) * y + _SHELF_PADDING + 1,  # TR - Y
                        (self.grid_size + 1) * (x + 1) - _SHELF_PADDING,  # BR - X
                        (self.grid_size + 1) * (y + 1) - _SHELF_PADDING,  # BR - Y
                        (self.grid_size + 1) * x + _SHELF_PADDING + 1,  # BL - X
                        (self.grid_size + 1) * (y + 1) - _SHELF_PADDING,  # BL - Y
                    ),
                ),
                ("c3B", 4 * shelf_color),
            )
        batch.draw()
        # 调试
        for shelf in env.shelfs:
            x, y = shelf.x, shelf.y
            y = self.rows - y - 1
            label_x = x * (self.grid_size + 1) + (1 / 2) * (self.grid_size + 1)
            label_y = (self.grid_size + 1) * y + (1 / 2) * (self.grid_size + 1)
            label = pyglet.text.Label(
                str(shelf.id),
                font_name="Calibri",
                font_size=8,
                bold=False,
                x=label_x,
                y=label_y,
                anchor_x="center",
                anchor_y="center",
                color=(255, 255, 255, 255),
            )
            label.draw()

    def _draw_goals(self, env):
        batch = pyglet.graphics.Batch()

        # draw goal boxes
        for goal in env.goals:
            x, y = goal
            y = self.rows - y - 1  # pyglet rendering is reversed
            batch.add(
                4,
                gl.GL_QUADS,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * x + 1,  # TL - X
                        (self.grid_size + 1) * y + 1,  # TL - Y
                        (self.grid_size + 1) * (x + 1),  # TR - X
                        (self.grid_size + 1) * y + 1,  # TR - Y
                        (self.grid_size + 1) * (x + 1),  # BR - X
                        (self.grid_size + 1) * (y + 1),  # BR - Y
                        (self.grid_size + 1) * x + 1,  # BL - X
                        (self.grid_size + 1) * (y + 1),  # BL - Y
                    ),
                ),
                ("c3B", 4 * _GOAL_COLOR),
            )
        batch.draw()

        # draw goal labels
        for goal_id, goal in enumerate(env.goals):
            x, y = goal
            y = self.rows - y - 1
            label_x = x * (self.grid_size + 1) + (1 / 2) * (self.grid_size + 1)
            label_y = (self.grid_size + 1) * y + (1 / 2) * (self.grid_size + 1)
            label = pyglet.text.Label(
                # "G",
                str(goal_id+1),
                font_name="Calibri",
                font_size=10,
                bold=False,
                x=label_x,
                y=label_y,
                anchor_x="center",
                anchor_y="center",
                color=(255, 0, 0, 255),
            )
            label.draw()

    # def _draw_trajs(self, env):
    #     agents = []
    #     batch = pyglet.graphics.Batch()

    #     radius = self.grid_size / 3

    #     resolution = 6

    #     for agent in env.agents:
    #         if agent.astar_path:
    #             traj = agent.astar_path
    #             for point in traj:
    #                 x, y = point
    #                 y = self.rows - y - 1 # pyglet rendering is reversed
    #                 label_x = x * (self.grid_size + 1) + (1 / 2) * (self.grid_size + 1)
    #                 label_y = (self.grid_size + 1) * y + (1 / 2) * (self.grid_size + 1)
    #                 label = pyglet.text.Label(
    #                     "111",
    #                     font_name="Calibri",
    #                     font_size=10,
    #                     bold=False,
    #                     x=label_x,
    #                     y=label_y,
    #                     anchor_x="center",
    #                     anchor_y="center",
    #                     color=(255, 0, 0, 255),
    #                 )
    #                 label.draw()


    def _draw_agents(self, env):
        agents = []
        batch = pyglet.graphics.Batch()

        radius = self.grid_size / 3

        resolution = 6

        for agent in env.agents:
            col, row = agent.x, agent.y
            row = self.rows - row - 1  # pyglet rendering is reversed

            # make a circle
            verts = []
            for i in range(resolution):
                angle = 2 * math.pi * i / resolution
                x = (
                    radius * math.cos(angle)
                    + (self.grid_size + 1) * col
                    + self.grid_size // 2
                    + 1
                )
                y = (
                    radius * math.sin(angle)
                    + (self.grid_size + 1) * row
                    + self.grid_size // 2
                    + 1
                )
                verts += [x, y]
            circle = pyglet.graphics.vertex_list(resolution, ("v2f", verts))

            draw_color = _AGENT_LOADED_COLOR if agent.carrying_shelf else _AGENT_COLOR

            glColor3ub(*draw_color)
            circle.draw(GL_POLYGON)

        for agent in env.agents:
            col, row = agent.x, agent.y
            row = self.rows - row - 1  # pyglet rendering is reversed

            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * col
                        + self.grid_size // 2
                        + 1,  # CENTER X
                        (self.grid_size + 1) * row
                        + self.grid_size // 2
                        + 1,  # CENTER Y
                        (self.grid_size + 1) * col
                        + self.grid_size // 2
                        + 1
                        + (
                            radius if agent.dir.value == Direction.RIGHT.value else 0
                        )  # DIR X
                        + (
                            -radius if agent.dir.value == Direction.LEFT.value else 0
                        ),  # DIR X
                        (self.grid_size + 1) * row
                        + self.grid_size // 2
                        + 1
                        + (
                            radius if agent.dir.value == Direction.UP.value else 0
                        )  # DIR Y
                        + (
                            -radius if agent.dir.value == Direction.DOWN.value else 0
                        ),  # DIR Y
                    ),
                ),
                ("c3B", (*_AGENT_DIR_COLOR, *_AGENT_DIR_COLOR)),
            )
        batch.draw()
        # 调试
        for agent in env.agents:
            x, y = agent.x, agent.y
            y = self.rows - y - 1
            label_x = x * (self.grid_size + 1) + (1 / 2) * (self.grid_size + 1)
            label_y = (self.grid_size + 1) * y + (1 / 2) * (self.grid_size + 1)
            label = pyglet.text.Label(
                str(agent.id),
                font_name="Calibri",
                font_size=8,
                bold=False,
                x=label_x,
                y=label_y,
                anchor_x="center",
                anchor_y="center",
                color=(0, 0, 0, 255),
            )
            label.draw()


        for agent in env.agents:
            if agent.astar_path:
                traj = agent.astar_path
                for point in traj:
                    y, x = point
                    y = self.rows - y - 1 # pyglet rendering is reversed
                    label_x = x * (self.grid_size + 1) + (1 / 2) * (self.grid_size + 1)
                    label_y = (self.grid_size + 1) * y + (1 / 2) * (self.grid_size + 1)
                    label = pyglet.text.Label(
                        ">",
                        font_name="Calibri",
                        font_size=10,
                        bold=False,
                        x=label_x,
                        y=label_y,
                        anchor_x="center",
                        anchor_y="center",
                        color=(255, 0, 0, 255),
                    )
                    label.draw()

    def _draw_badge(self, row, col, index):
        resolution = 6
        radius = self.grid_size / 5

        badge_x = col * (self.grid_size + 1) + (3 / 4) * (self.grid_size + 1)
        badge_y = (
            self.height
            - (self.grid_size + 1) * (row + 1)
            + (1 / 4) * (self.grid_size + 1)
        )

        # make a circle
        verts = []
        for i in range(resolution):
            angle = 2 * math.pi * i / resolution
            x = radius * math.cos(angle) + badge_x
            y = radius * math.sin(angle) + badge_y
            verts += [x, y]
        circle = pyglet.graphics.vertex_list(resolution, ("v2f", verts))
        glColor3ub(*_WHITE)
        circle.draw(GL_POLYGON)
        glColor3ub(*_BLACK)
        circle.draw(GL_LINE_LOOP)
        label = pyglet.text.Label(
            str(index),
            font_name="Times New Roman",
            font_size=9,
            bold=True,
            x=badge_x,
            y=badge_y + 2,
            anchor_x="center",
            anchor_y="center",
            color=(*_BLACK, 255),
        )
        label.draw()
