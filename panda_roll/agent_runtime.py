# -*- coding: utf-8 -*-
"""agent_runtime.py —— TENN 智能体闭环（感知→认知→记忆→决策→动作→反馈→通路更新）

这一层补的是之前一直缺的那一环：**它有一只手，世界会回话**。

闭环六段与实现对应
------------------
1. 感知：`observe()` 把世界渲染成帧喂给核心（`TENNRuntime.step`），返回前端事件。
2. 认知：概念账本 + 本拍视觉事件共同给出"我认出了哪些对象、各自在哪"。
3. 记忆：对象恒常——本拍看不见目标时，用 `_last_seen` 里最近一次真实观测到的
   位置继续推理（不是读世界真值）。
4. 决策：4 个方向动作候选，每个候选的信号 = 目标概念活性 × 目标在该方向的
   偏置分量，进**本地脉冲闸门** `output_gate` 得增益，再与该动作的**输出通路
   权重**相乘，取最大者执行。没有统计分类头，没有 softmax。
5. 动作：交给 `AgentWorld.step`，世界给出新帧 + 环境信用。
6. 反馈：信用回灌走既有 `FullPlasticity` 输出通路（`note_active` 登记迹 →
   `gate_consolidation` 门控固化 → `delayed_credit` 环境信用落权 → `homeostasis`
   归一）。核心突触完全不动。

红线自检
--------
- 决策 = 本地脉冲闸门裁决（`output_gate`），远端/统计只作参考，不参与。
- 环境成败信号只出现在输出通路，`main_chain_change=none`。
- 同源归并、深层 LIF、三态、量子不确定性一律未触碰。
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_ROOT = os.path.dirname(HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tenn_runtime import TENNRuntime          # noqa: E402
from agent_world import AgentWorld, SELF_COLOR, SELF_KIND  # noqa: E402

ACTIONS = ('up', 'down', 'left', 'right')


class TENNAgent:
    """脉冲智能体：世界 + 核心 + 动作闸门 + 输出通路信用。"""

    def __init__(self, scale='small', seed=1, out_dir=None, core_overrides=None,
                 explore_eps=0.06, lr_credit=0.03, use_shaping=True):
        self.rt = TENNRuntime(scale=scale, seed=seed, out_dir=out_dir,
                              core_overrides=core_overrides)
        self.inner = self.rt.inner
        self.world = AgentWorld(seed=seed)
        self.fp = getattr(self.inner, 'plasticity', None)
        if self.fp is None:
            self.fp = getattr(getattr(self.inner, 'model', None), 'plasticity', None)
        self.gate = getattr(self.inner, 'gating', None) or getattr(self.inner, 'gate', None)
        self.rng = np.random.RandomState(seed + 7)
        self.explore_eps = float(explore_eps)
        self.lr_credit = float(lr_credit)
        self.use_shaping = bool(use_shaping)
        # 动作通路初值：四个方向等权（起步不知道往哪走，靠闸门+信用学出来）
        self.act_w = {a: 0.25 for a in ACTIONS}
        # 情境化动作权重：key=(qx,qy) 目标相对自身的象限(±1)，值={动作:权重}
        # 为什么必须分情境：同一个 up 在下方是有利的、贴顶边就撞墙挨罚，全局单权重
        # 会把两种信用平均掉 → up 被压死。全局权重学"动作本身可靠度"，情境权重学
        # "这个象限该用哪个动作"，二者相乘。这是"共享权重可以，但要能分开"的物理实现。
        self.act_ctx = {}
        self.lr_ctx = 0.22
        self._pending_ctx = None
        self._last_seen = None        # 目标最后被真实观测到的位置（对象恒常）
        self._last_self = [8.0, 8.0]  # 自身最后被真实观测到的位置
        self._pending_key = None
        self.episode_log = []
        self.decision_log = []

    # ------------------------------------------------------------------ #
    # 感知
    # ------------------------------------------------------------------ #
    def observe(self, instruction=None, credit=0.0):
        """渲染 → 核心推进一拍 → 前端事件。"""
        frame = self.world.render()
        res = self.rt.step(vision=frame, text=instruction, credit=0)
        evs = getattr(self.inner.perception, 'step_events', []) or []
        return frame, evs, res

    def _locate(self, evs, target_obj):
        """从本拍视觉事件里定位「自身」与「目标」；找不到就回落记忆。

        位置只从感知事件 `feats.cx/cy` 取（前端真实输出），不读世界坐标。
        """
        self_pos = None
        tgt_pos = None
        tgt_color = 'color_%d' % int(target_obj['color'])
        for e in evs:
            if e.get('modality') != 'vision':
                continue
            tags = e.get('tags') or []
            f = e.get('feats') or {}
            self_tag = 'color_%d' % SELF_COLOR
            # 粘连判定：一个连通域同时带自身色与目标色，说明两者已经并成一团，
            # 质心落在中间，用它定位会把自身和目标都算错 → 整条 episode 打转。
            # 这种 blob 一律判不可信，保持上次记忆（本体感觉会补上自身位移）。
            if self_tag in tags and tgt_color in tags and self_tag != tgt_color:
                continue
            if self_tag in tags:
                self_pos = (float(f.get('cx', 0.0)), float(f.get('cy', 0.0)))
            elif tgt_color in tags:
                tgt_pos = (float(f.get('cx', 0.0)), float(f.get('cy', 0.0)))
        if self_pos is None:
            self_pos = tuple(self._last_self)
        else:
            self._last_self = [self_pos[0], self_pos[1]]
        if tgt_pos is None:
            tgt_pos = self._last_seen          # 对象恒常：记忆替代缺失观测
        else:
            self._last_seen = tgt_pos
        return self_pos, tgt_pos

    # ------------------------------------------------------------------ #
    # 决策（本地脉冲闸门）
    # ------------------------------------------------------------------ #
    def _dir_bucket(self, self_pos, tgt_pos):
        dx = tgt_pos[0] - self_pos[0]
        dy = tgt_pos[1] - self_pos[1]
        if abs(dx) >= abs(dy):
            return 'R' if dx >= 0 else 'L'
        return 'D' if dy >= 0 else 'U'

    def _ctx_w(self, qx, qy, act):
        """取情境权重；未见过该象限则给中性 0.5（不压全局权重）。"""
        d = self.act_ctx.get((qx, qy))
        if d is None:
            return 0.5
        return float(d.get(act, 0.5))

    def _bump_ctx(self, qx, qy, act, reward):
        d = self.act_ctx.setdefault((qx, qy), {a: 0.5 for a in ACTIONS})
        v = float(d.get(act, 0.5)) + self.lr_ctx * reward
        d[act] = min(4.0, max(0.05, v))
        # 同一象限内做竞争归一，保证"分开"后不整体膨胀
        s = sum(d.values())
        for k in d:
            d[k] = min(4.0, max(0.05, d[k] * 2.0 / s))
        return d

    def _signal(self, act, dx, dy):
        """动作信号：目标在该方向上的单位偏置（只看主方向，0~1）。"""
        ax, ay = 0.0, 0.0
        if act == 'up':
            ay = -dy
        elif act == 'down':
            ay = dy
        elif act == 'left':
            ax = -dx
        elif act == 'right':
            ax = dx
        v = max(ax, 0.0) + max(ay, 0.0)
        n = abs(dx) + abs(dy) + 1e-6
        return min(1.0, v / n)

    def decide(self, evs, target_obj, concept_active=1.0):
        """四方向候选 → 闸门增益 × 动作通路权重 → 取最大。"""
        self_pos, tgt_pos = self._locate(evs, target_obj)
        if tgt_pos is None:
            return None, {'reason': 'no_target_memory'}
        dx = tgt_pos[0] - self_pos[0]
        dy = tgt_pos[1] - self_pos[1]
        dist = math.hypot(dx, dy)
        bucket = self._dir_bucket(self_pos, tgt_pos)
        qx = 1 if dx >= 0 else -1
        qy = 1 if dy >= 0 else -1
        scores = {}
        gains = {}
        sigs = {}
        for a in ACTIONS:
            sig = self._signal(a, dx, dy) * max(0.0, float(concept_active))
            sigs[a] = sig
            g = 0.0
            if self.gate is not None and sig > 0.0:
                try:
                    g = float(self.gate.output_gate('act', np.array([sig])))
                except Exception:
                    g = sig
            else:
                g = sig
            gains[a] = g
            scores[a] = g * self.act_w[a] * self._ctx_w(qx, qy, a)
        # 闸门先筛候选：只有"确实指向目标"的方向才进竞争。
        # 为什么必须筛：未经筛选时，无证据方向的分数恒为 0，若唯一有证据的方向
        # 权重被压到很低（g*w 也≈0），argmax 会在平票里按列表顺序取 'up' →
        # 系统性朝反方向走，走满超时。筛过之后，"没证据"不再等同于"有证据但弱"。
        cands = [a for a in ACTIONS if sigs[a] > 0.0] or list(ACTIONS)
        # 探索：极低概率随机动作（脉冲闸门在均衡时的不确定性，不是策略外挂）
        if self.rng.rand() < self.explore_eps:
            act = ACTIONS[int(self.rng.randint(len(ACTIONS)))]
        else:
            act = max(cands, key=lambda k: scores[k])
        self._pending_ctx = (qx, qy)
        info = {'self': [round(v, 1) for v in self_pos],
                'target': [round(v, 1) for v in tgt_pos],
                'dist': round(dist, 2), 'bucket': bucket,
                'gains': {k: round(v, 3) for k, v in gains.items()},
                'scores': {k: round(v, 3) for k, v in scores.items()},
                'weights': {k: round(v, 3) for k, v in self.act_w.items()}}
        self.decision_log.append(info)
        return act, info

    # ------------------------------------------------------------------ #
    # 动作 + 反馈
    # ------------------------------------------------------------------ #
    def _register_action(self, act):
        """只登记本次要执行的那条动作通路，保证信用不扩散到别的动作。"""
        if self.fp is None:
            return None
        key = ('act', act)
        rec = self.fp.output_links.get(key)
        if rec is None:
            self.fp.output_links[key] = {'w': self.act_w[act], 'trace': 0.0,
                                         'born': self.rt.t, 'last_active': self.rt.t}
            rec = self.fp.output_links[key]
        rec['trace'] = min(getattr(self.fp, 'trace_max', 2.0),
                           rec.get('trace', 0.0) + getattr(self.fp, 'trace_inc', 0.2))
        rec['last_active'] = self.rt.t
        self._pending_key = key
        return key

    def _integrate_self(self, wall):
        """本体感觉：按刚执行的动作积分自身位置。

        为什么需要：自身与目标 blob 粘连时视觉定位整段不可信，若只靠视觉，
        自身位置会停在旧值，方向就算错。这里用"执行了什么动作"做积分，等价于
        真实机器人的里程计，不读世界坐标。撞墙那一步按边界夹住。
        """
        if self._pending_key is None:
            return
        act = self._pending_key[1]
        step_px = float(getattr(self.world, 'step_px', 2.0))
        size = float(getattr(self.world, 'size', 16))
        lo, hi = 1.2, size - 1.2
        x, y = self._last_self[0], self._last_self[1]
        if act == 'up' and not wall:
            y -= step_px
        elif act == 'down' and not wall:
            y += step_px
        elif act == 'left' and not wall:
            x -= step_px
        elif act == 'right' and not wall:
            x += step_px
        self._last_self = [min(hi, max(lo, x)), min(hi, max(lo, y))]

    def learn(self, reward, wall=False):
        """环境信用 → 输出通路权重（门控固化 + 信用落权 + 归一）。

        wall=True 表示这一步被边界夹住（实际位移小于名义步长），此时只按真实
        可行位移积分自身位置，避免本体感觉自己骗自己。
        """
        self._integrate_self(wall)
        if self.fp is None or self._pending_key is None:
            return None
        act = self._pending_key[1]
        rec = self.fp.output_links.get(self._pending_key)
        if rec is None:
            return None
        # 门控固化：迹 × 门增益（正向成功才固化）
        if reward > 0:
            try:
                self.fp.gate_consolidation({'k': rec}, min(1.0, abs(reward)))
            except Exception:
                pass
        # 环境信用直接落权（等价于 delayed_credit 的单条精确形式）
        rec['w'] = float(rec.get('w', 0.0)) + self.lr_credit * reward * float(
            rec.get('trace', 0.0))
        rec['w'] = min(2.0, max(0.02, rec['w']))
        self.act_w[act] = rec['w']
        # 情境权重同步更新：把信用记到"这次看到的是哪个象限"上
        if self._pending_ctx is not None:
            self._bump_ctx(self._pending_ctx[0], self._pending_ctx[1], act, reward)
        return {a: round(v, 3) for a, v in self.act_w.items()}

    # ------------------------------------------------------------------ #
    # 认人：先把世界里的对象看清楚，形成概念锚点
    # ------------------------------------------------------------------ #
    def pretrain_scene(self, ticks=48, instruction=None):
        """同场喂入 4 个对象若干拍，让核心立住概念锚点。

        为什么必须有这一步：概念形成需要跨形成周期（form_period=5、phase_match=1）
        累积证据，2 拍内账本恒为 0。没有锚点就没有"认知"，动作就只能靠硬写规则，
        那就不是智能体了。
        """
        if not self.world.objects:
            self.world.reset_episode()      # 世界未初始化时先摆一次场（否则只有自己）
        frame = self.world.render()
        for _ in range(max(1, int(ticks))):
            self.rt.step(vision=frame, text=instruction, credit=0)
        return len(self.rt.concept.concepts)

    def concept_of_color(self, color):
        """按颜色标签找目标概念（颜色在场景里唯一，可作定位键）。"""
        want = 'color_%d' % int(color)
        best, best_act = None, -1.0
        for cid, oc in self.rt.concept.concepts.items():
            a = oc.get('attrs') or {}
            if a.get('vision_color') == want:
                act = float(oc.get('active', 0.0))
                if act > best_act:
                    best, best_act = cid, act
        return best, max(0.0, best_act)

    # ------------------------------------------------------------------ #
    # 一个 episode
    # ------------------------------------------------------------------ #
    def run_episode(self, instruction_text=None, train=True, verbose=False,
                    use_concept_drive=True):
        tgt = self.world.reset_episode()
        self._last_seen = None
        self._last_self = [8.0, 8.0]
        trace = []
        reward = 0.0
        step = 0
        acted = 0
        # 首拍感知
        instr = instruction_text if (instruction_text and step % 6 == 0) else None
        _frame, evs, _res = self.observe(instruction=instr)
        while not self.world.done:
            # 概念活性：目标概念在账本里的真实活跃度（认知驱动动作）
            cid, cact = self.concept_of_color(tgt['color'])
            ca = cact if use_concept_drive else 1.0
            act, info = self.decide(evs, tgt, concept_active=ca)
            if act is None:
                trace.append({'t': step, 'act': None, 'reason': info.get('reason')})
                break
            info['concept'] = cid
            info['concept_active'] = round(ca, 3)
            if train:
                self._register_action(act)
            _f2, r, _done, winfo = self.world.step(act)
            if train:
                self.learn(r if self.use_shaping else
                           (1.0 if r > 0.5 else (-1.0 if r < -0.5 else 0.0)),
                           wall=bool(winfo.get('wall')))
            reward += r
            trace.append({'t': step, 'act': act, 'r': round(r, 3),
                          'dist': winfo['dist_after'], 'bucket': info['bucket'],
                          'ca': round(ca, 3)})
            step += 1
            acted += 1
            if verbose:
                print(step, act, winfo)
            if self.world.done:
                break
            # 下一拍感知（新帧由动作后的世界给出）
            instr = instruction_text if step % 6 == 0 else None
            _frame, evs, _res = self.observe(instruction=instr)
        ok = self.world.reward == 1
        rec = {'reach': bool(ok), 'steps': self.world.steps,
               'reward': round(reward, 3), 'trace': trace,
               'weights': {a: round(v, 3) for a, v in self.act_w.items()},
               'target': (tgt['kind'], tgt['color'])}
        self.episode_log.append(rec)
        return rec

    # ------------------------------------------------------------------ #
    def train(self, n_episodes=40, instruction='go to the target object', verbose=False):
        hits = []
        for i in range(n_episodes):
            r = self.run_episode(instruction_text=instruction, train=True,
                                 verbose=verbose and i < 2)
            hits.append(1 if r['reach'] else 0)
            if verbose:
                print('ep %d/%d reach=%s steps=%d w=%s'
                      % (i + 1, n_episodes, r['reach'], r['steps'], r['weights']))
        self.train_hits = hits
        return hits

    def evaluate(self, n_episodes=20, instruction='go to the target object'):
        """评测：**不学习**（train=False），只看现有权重下的表现。"""
        hits = []
        for _ in range(n_episodes):
            r = self.run_episode(instruction_text=instruction, train=False)
            hits.append(1 if r['reach'] else 0)
        return hits

    def summary(self):
        return {'act_weights': {a: round(v, 3) for a, v in self.act_w.items()},
                'concepts': len(self.rt.concept.concepts),
                'train_rate': (sum(self.train_hits) / len(self.train_hits)
                               if getattr(self, 'train_hits', None) else None),
                'stats': self.rt.stats()}
