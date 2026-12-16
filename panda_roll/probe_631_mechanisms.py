# -*- coding: utf-8 -*-
"""probe_631_mechanisms.py —— #631 九卡点机制件接入后验证。

用 Curriculum 跑 small 课程 1 轮，确认新件接入不崩，读各机制件 summary。
对照：ts_enabled False/True 各跑一次，看时序对齐对课程的副作用。
"""
import sys, os, json, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum


def run(ts_enabled):
    out_dir = os.path.join(HERE, 'outputs', 'probe_631')
    c = Curriculum(out_dir=out_dir, scale_name='small',
                   core_overrides={'ts_enabled': ts_enabled})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):   # 抑制课程内部冗长打印
        summary = c.run(rounds=1)
    m = c.model
    return {
        'ts_enabled': ts_enabled,
        'end_concepts': summary['end_concepts'],
        'end_named': summary['end_named'],
        'end_part_of': summary['end_part_of'],
        'end_confidence': summary['end_confidence'],
        'end_abstain': summary['end_abstain'],
        'first_task_identity': summary['first_task_identity'],
        'old_task_retained': summary['old_task_retained'],
        'anchor_graph': m.anchor_graph.summary(),
        'permanence': m.permanence.summary(),
        'silent_leak': m.silent_leak.summary(),
        'goal_stack': m.goal_stack.summary(),
        'growth_bounds': m.growth_bounds.summary(),
        'output_anchor': m.output_anchor.summary(),
        'stability': m.stability.summary(),
        'branch_final': m.reasoning_core.last_branch,
    }


if __name__ == '__main__':
    out = []
    for ts in (False, True):
        try:
            r = run(ts)
            out.append(r)
            print(f"\n### ts={ts} OK concepts={r['end_concepts']} named={r['end_named']} "
                  f"conf={r['end_confidence']} abstain={r['end_abstain']} "
                  f"retained={r['old_task_retained']}")
            print(f"    S9首任务={r['first_task_identity']}")
            print(f"    anchors={r['anchor_graph']['n_anchors']} merges={r['anchor_graph']['n_merges']} "
                  f"held={r['permanence']['n_kept']} latent={r['silent_leak']['n_latent']} "
                  f"promoted={r['silent_leak']['n_promoted']}")
            print(f"    goals={r['goal_stack']['depth']} reanchors={r['goal_stack']['n_reanchor']} "
                  f"deviate={r['goal_stack']['drift_count']} protect={r['growth_bounds']['n_protect']} "
                  f"actions={r['output_anchor']['n_actions']} precond_fail={r['output_anchor']['n_precondition_fail']} "
                  f"stab={r['stability']['n_events']}")
        except Exception as ex:
            import traceback
            print(f"\n### ts={ts} FAIL: {ex}")
            traceback.print_exc()
            out.append({'ts_enabled': ts, 'error': str(ex)})
    with open(os.path.join(HERE, 'probe_631_out.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print('\n=== written probe_631_out.json ===')
