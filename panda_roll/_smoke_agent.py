# -*- coding: utf-8 -*-
"""冒烟：智能体闭环最小验证（世界→感知→决策→动作→反馈）。"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from agent_runtime import TENNAgent

if __name__ == '__main__':
    t0 = time.time()
    ag = TENNAgent(scale='small', seed=1)
    print('fp:', ag.fp is not None, 'gate:', ag.gate is not None)
    n = ag.pretrain_scene(ticks=60, instruction='go to the target object')
    print('pretrain concepts:', n)
    for c in ag.rt.concepts():
        print(' ', c)
    r = ag.run_episode(instruction_text='go to the target object', verbose=True)
    print('episode:', r['reach'], r['steps'], r['weights'])
    print('concepts:', len(ag.rt.concept.concepts))
    print('decisions:', ag.decision_log[-3:])
    print('用时 %.1fs' % (time.time() - t0))
