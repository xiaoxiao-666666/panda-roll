# -*- coding: utf-8 -*-
"""#721 索引后真实课程 profile（只训练 96 身份，不改模型）。"""
import cProfile
import pstats
import probe_721_cluster_index as Q

pr = cProfile.Profile()
pr.enable()
r = Q.one(96, True)
pr.disable()
print('RESULT', r, flush=True)
pstats.Stats(pr).strip_dirs().sort_stats('cumulative').print_stats(40)
