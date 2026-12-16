# -*- coding: utf-8 -*-
"""agent_world.py —— 智能体的世界（格子环境 + 视觉渲染 + 动作 + 环境信用）

为什么要有这一层
----------------
之前的模型全部停在"内部状态"：概念立住了、链走通了、闸门放行了，但没有一只手
去动世界，也没有世界回来告诉它对不对。没有这一层，它永远只是实验台，不是智能体。

本件的边界
----------
- **纯环境层**：这里的一切（对象坐标、任务目标、成败判定）都是"世界的事实"，
  属于环境标签，只允许作为 credit 进入输出通路，绝不进核心突触。
- 不调核心任何内部函数，只提供 render()/step()。

世界规格（默认 16×16 画布，8×8 逻辑格，每格 2 像素）
------------------------------------------------------
- 智能体自身画成固定身份（cross + color 15），这样"我"在概念账本里是一个稳定锚点，
  不会因为移动变成新概念。
- 对象 4 个：位置四角 (4,4)/(12,4)/(4,12)/(12,12)，半径 2.2，最小圆心距 8，
  不会与自身标记或其他对象粘连成一个连通域。
- 动作：up/down/left/right，每步 2 像素（一格）；撞墙无效但计入失败。
- 到达判定：与目标圆心距离 ≤ 3.2（约 1.5 格）。
"""
import math

import numpy as np

SELF_KIND = 'cross'
SELF_COLOR = 15
SELF_R = 1.5

SHAPES = ('circle', 'square', 'triangle', 'diamond')
COLORS = (1, 2, 3, 4)


def draw(img, kind, color, cx, cy, r):
    """像素级图元渲染（与探针同一套画法，保证前端分类口径一致）。"""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == 'circle':
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    elif kind == 'square':
        m = (np.abs(xx - cx) <= r * 0.85) & (np.abs(yy - cy) <= r * 0.85)
    elif kind == 'triangle':
        k = math.sqrt(3.0)
        m = ((yy - cy) >= -r) & ((yy - cy) <= r * 0.5) & \
            (np.abs(xx - cx) <= (r * 0.5 - (yy - cy)) * k / 1.5 * 0.86)
    elif kind == 'diamond':
        m = (np.abs(xx - cx) + np.abs(yy - cy)) <= r * 1.15
    elif kind == 'ring':
        d = (yy - cy) ** 2 + (xx - cx) ** 2
        m = (d <= r * r) & (d >= (r * 0.55) ** 2)
    elif kind == 'cross':
        m = ((np.abs(xx - cx) <= r * 0.3) & (np.abs(yy - cy) <= r)) | \
            ((np.abs(yy - cy) <= r * 0.3) & (np.abs(xx - cx) <= r))
    else:
        raise ValueError(kind)
    img[m] = color


class AgentWorld:
    """格子世界：对象布局 + 智能体位置 + 动作推进 + 环境信用。"""

    SLOTS = ((4.0, 4.0), (12.0, 4.0), (4.0, 12.0), (12.0, 12.0))

    def __init__(self, size=16, seed=1, step_px=2.0, hit_dist=3.2,
                 max_steps=28):
        self.size = int(size)
        self.rng = np.random.RandomState(seed)
        self.step_px = float(step_px)
        self.hit_dist = float(hit_dist)
        self.max_steps = int(max_steps)
        self.objects = []
        self.agent = [8.0, 8.0]
        self.target = None          # 目标对象下标
        self.steps = 0
        self.wall_hits = 0
        self.done = False
        self.reward = 0

    # ------------------------------------------------------------------ #
    def reset_episode(self, task_kind=0):
        """开新任务：随机摆对象 + 随机选目标。

        task_kind=0 视觉目标（形状+颜色）；=1 听觉目标（音高线索，由探针注入）。
        """
        self.objects = []
        order = self.rng.permutation(len(self.SLOTS))
        for i, si in enumerate(order):
            self.objects.append({'kind': SHAPES[i % len(SHAPES)],
                                 'color': int(COLORS[i % len(COLORS)]),
                                 'x': float(self.SLOTS[si][0]),
                                 'y': float(self.SLOTS[si][1]),
                                 'r': 2.2, 'id': i})
        self.agent = [8.0, 8.0]
        self.target = int(self.rng.randint(len(self.objects)))
        self.steps = 0
        self.wall_hits = 0
        self.done = False
        self.reward = 0
        return self.objects[self.target]

    # ------------------------------------------------------------------ #
    def render(self):
        img = np.zeros((self.size, self.size), dtype=np.int32)
        for o in self.objects:
            draw(img, o['kind'], o['color'], o['x'], o['y'], o['r'])
        # 自身标记最后画，保证不被对象覆盖（自身固定在画面中央附近，不与对象粘连）
        draw(img, SELF_KIND, SELF_COLOR, self.agent[0], self.agent[1], SELF_R)
        return img

    def render_single(self, idx, with_self=False):
        """只画一个对象（放在画面正中），用于"教它认物"阶段：视觉与声音一一对应。"""
        img = np.zeros((self.size, self.size), dtype=np.int32)
        o = self.objects[idx]
        draw(img, o['kind'], o['color'], self.size / 2.0, self.size / 2.0, 3.2)
        if with_self:
            draw(img, SELF_KIND, SELF_COLOR, self.agent[0], self.agent[1], SELF_R)
        return img

    # ------------------------------------------------------------------ #
    def _to_target(self):
        o = self.objects[self.target]
        return math.hypot(o['x'] - self.agent[0], o['y'] - self.agent[1])

    def step(self, action):
        """执行一个动作，返回 (frame, reward, done, info)。

        reward：到达 +1；撞墙/超时 -1；其余 0（稀疏信用，逼它学方向而不是学小动作）。
        """
        if self.done:
            return self.render(), 0, True, {'reason': 'already_done'}
        d0 = self._to_target()
        dx, dy = 0.0, 0.0
        if action == 'up':
            dy = -self.step_px
        elif action == 'down':
            dy = self.step_px
        elif action == 'left':
            dx = -self.step_px
        elif action == 'right':
            dx = self.step_px
        lo, hi = 1.2, self.size - 1.2
        nx = min(hi, max(lo, self.agent[0] + dx))
        ny = min(hi, max(lo, self.agent[1] + dy))
        wall = (nx != self.agent[0] + dx) or (ny != self.agent[1] + dy)
        self.agent = [nx, ny]
        self.steps += 1
        if wall:
            self.wall_hits += 1
        d1 = self._to_target()
        info = {'dist_before': round(d0, 2), 'dist_after': round(d1, 2),
                'wall': bool(wall), 'steps': self.steps}
        if d1 <= self.hit_dist:
            self.reward = 1
            self.done = True
            info['reason'] = 'reach'
        elif self.steps >= self.max_steps:
            self.reward = -1
            self.done = True
            info['reason'] = 'timeout'
        else:
            # 环境层塑形信用：这一步让它更近了给正、更远了给负，撞墙额外负。
            # 为什么需要：纯稀疏奖励（只有到达才 +1）在 8×8 世界里一次 episode 只
            # 有一个正信号，脉冲动作通路学不出"往哪走"。塑形值仍在环境层，只作
            # credit 进输出通路，不进核心。
            prog = 0.4 * (1.0 if d1 < d0 else (-1.0 if d1 > d0 else 0.0))
            self.reward = prog - (0.3 if wall else 0.0)
        return self.render(), self.reward, self.done, info

    # ------------------------------------------------------------------ #
    def summary(self):
        return {'agent': [round(v, 1) for v in self.agent],
                'target': self.target,
                'target_obj': (self.objects[self.target] if self.target is not None
                               else None),
                'dist': round(self._to_target(), 2) if self.target is not None else None,
                'steps': self.steps, 'done': self.done, 'reward': self.reward}
