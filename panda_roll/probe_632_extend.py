# -*- coding: utf-8 -*-
"""probe_632_extend.py —— 验证"给足时间旧任务能否保留"。

标准 small 课程跑完（S11 末推理柱仍卡 premise）后，继续喂蓝圆输入额外拍，
逐拍看推理柱 stage / last_conclusion.winner。若最终 conclude 蓝圆，证明旧任务
表征仍在、只是 S11 段 16 拍不足以完成推理周期；若仍不结论或仍三角，则是真表征问题。
"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, FRAME_CIRCLE, LOW, QUESTION_SOUND

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_632'),
               scale_name='small', core_overrides={'ts_enabled': False})
with contextlib.redirect_stdout(io.StringIO()):
    summary = c.run(rounds=1)
m = c.model
print('标准课程末: S11 winner=', summary['recheck_identity'],
      ' retained=', summary['old_task_retained'])

# 继续喂蓝圆输入额外 20 拍（与 S11 同型：蓝圆视觉 + LOW 音频）
t0 = c.t
eng = m.contract.reasoning_engine()
print('\n继续喂蓝圆（延长 S11）：t stage concl_winner concl_t winner_identity')
from train_curriculum import _concept_identity
for i in range(20):
    ext = {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}
    if i == 0:
        ext['text'] = QUESTION_SOUND
    m.step(t0 + i, ext, credit=0)
    concl = m.contract.last_conclusion()
    w = concl.get('winner') if concl else None
    wid = _concept_identity(m, w) if w is not None else None
    print(f'  {t0+i} {eng.stage:12s} {str(w):>5} {str(concl.get("t") if concl else None):>6} {wid}')
