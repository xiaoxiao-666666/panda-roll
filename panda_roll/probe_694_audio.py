# -*- coding: utf-8 -*-
"""probe_694_audio.py —— 听觉独立理解现状实测。

纯听觉（无视觉）分三段喂不同音高模式（LOW/HIGH/WEAK），测：
  - 纯听觉能否形成概念（概念主锚点是视觉，纯听觉是否被防污染闸/锚点逻辑挡住）。
  - 形成的概念是否带可区分的音频签名（low/high/weak 分档）。
  - 复现某音高时活跃是否落在对应听觉概念上（听觉选择性）。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, SCALES


def main(seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_694'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    segs = [('low', LOW), ('high', HIGH), ('weak', WEAK)]
    for name, aud in segs:
        for i in range(36):
            m.step(t, {'audio': aud[i % len(aud)]}, credit=0); t += 1
    print(f'seed={seed} 纯听觉训练后概念数={len(cm.concepts)}', flush=True)
    for cid, oc in cm.concepts.items():
        aud_sig = {k: round(v, 3) for k, v in (oc['sig'].get('audio') or {}).items()}
        print(f'  cid={cid} status={oc["status"]} audio_sig={aud_sig} '
              f'attrs={oc["attrs"]} vis={bool(oc["sig"].get("vision"))}', flush=True)
    # 听觉复现选择性：重放各音档，看活跃概念的音频签名是否对应
    for name, aud in segs:
        for i in range(12):
            m.step(t, {'audio': aud[i % len(aud)]}, credit=0); t += 1
        act = cm.active_concepts()
        sigs = []
        for cid in act:
            d = cm.concepts[cid]['sig'].get('audio') or {}
            top = max(d.items(), key=lambda kv: kv[1])[0] if d else None
            sigs.append(top)
        print(f'  复现[{name}] 活跃概念数={len(act)} 主导音频标签={sigs}', flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s)
