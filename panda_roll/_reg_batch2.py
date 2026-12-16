# -*- coding: utf-8 -*-
"""回归 + 宽色域补点（后台，分批一次性跑完）。"""
import os
import subprocess
import sys
import time

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
log = open(os.path.join(HERE, 'outputs', 'reg_batch2.log'), 'a', encoding='utf-8')


def run(tag, args, extra_env=None):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    env.update(extra_env or {})
    t0 = time.time()
    p = subprocess.run([PY] + args, env=env, capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    log.write('\n===== %s (%.1fs, rc=%d) =====\n' % (tag, time.time() - t0, p.returncode))
    log.write((p.stdout or '')[-3000:])
    log.write((p.stderr or '')[-1200:])
    log.flush()


run('eng_A', ['probe_706_eng.py', 'small', '1'], {'ONLY': 'A'})
run('audio_dedup', ['probe_702_audio_dedup.py'])
run('four_caps', ['probe_705_four_caps.py'])
for l1, sd in ((96, 2), (96, 3), (1024, 2), (1024, 3)):
    run('cap_l1_%d_seed_%d' % (l1, sd),
        ['probe_709_concept_capacity.py', 'n=48', str(l1), 'seed=%d' % sd])
# 宽色域补点：身份上限从 128 抬到 256 后，看 512 宽能装多少（n=192，比 256 省 25% 课时）
run('cap_wide512_n192', ['probe_709_concept_capacity.py', 'n=192', '512', 'wide=1'])
run('cap_wide96_n192', ['probe_709_concept_capacity.py', 'n=192', '96', 'wide=1'])
log.write('\nBATCH2 DONE\n')
log.close()
