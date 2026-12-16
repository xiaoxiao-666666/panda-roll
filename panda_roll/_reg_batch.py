# -*- coding: utf-8 -*-
"""回归批次（后台）：离线 74 项 + #708 开放域五段 + 容量曲线多 seed 压噪。"""
import subprocess, sys, os, time

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
env = dict(os.environ, PYTHONIOENCODING='utf-8')
log = open(os.path.join(HERE, 'outputs', 'reg_batch.log'), 'a', encoding='utf-8')

def run(tag, args):
    t0 = time.time()
    p = subprocess.run([PY] + args, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    log.write('\n===== %s (%.1fs, rc=%d) =====\n' % (tag, time.time() - t0, p.returncode))
    log.write((p.stdout or '')[-4000:])
    log.write((p.stderr or '')[-1500:])
    log.flush()

run('offline', ['tests_offline.py'])
run('openworld', ['probe_708_open_world.py', 'A', 'B', 'C', 'D', 'E'])
run('eng_A', ['probe_706_eng.py'])
run('audio_dedup', ['probe_702_audio_dedup.py'])
run('four_caps', ['probe_705_four_caps.py'])
for l1, sd in ((96, 2), (96, 3), (1024, 2), (1024, 3)):
    run('cap_l1_%d_seed_%d' % (l1, sd), ['probe_709_concept_capacity.py', 'n=48', 'l1=%d' % l1, 'seed=%d' % sd])
log.write('\nBATCH DONE\n')
log.close()
