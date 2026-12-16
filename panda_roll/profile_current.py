# -*- coding: utf-8 -*-
"""#724/#726 后当前默认路径 64 身份 profile。"""
import cProfile
import pstats
import probe_721_cluster_index as Q

pr = cProfile.Profile()
pr.enable()
r = Q.one(64, True)
pr.disable()
print('RESULT', {k: v for k, v in r.items() if k != 'ids'}, 'concepts', len(r['ids']), flush=True)
pstats.Stats(pr).strip_dirs().sort_stats('cumulative').print_stats(45)
