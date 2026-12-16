# -*- coding: utf-8 -*-
"""probe_698_real_corpus.py —— 真实语料工程化：开放句式文本-对象共现绑定与检索。

与合成标签课程的区别：文本不再是固定模板 'this is the blue circle'，而是每个对象
配多条不同句式/词汇的自然句子（功能词、位置词、形容词各异），另留 2 句**训练中
不出现**的保留句式做复现检索。

机制边界（诚实判据）：TENN 文本是脉冲共现绑定，不是统计语义理解。因此只要求
「共享内容词（形状名/颜色名）的检索命中正确对象」，不要求同义词/代词语义泛化；
训练未出现过的全新内容词应表现为弱证据而非强行识别。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame, SCALES

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
# 对象 → (视觉颜色编号, 真实颜色词)
OBJECTS = [('circle', 1, 'blue'), ('square', 2, 'red'), ('triangle', 3, 'green'),
           ('circle', 2, 'red'), ('square', 1, 'blue'), ('circle', 4, 'yellow')]

# 每对象 6 句训练句 + 2 句保留句（真实句式，词汇/结构各异，共享形状名与颜色名）
CORPUS = {
    ('circle', 'blue'): [
        'a small blue circle rests quietly on the wooden table',
        'the round blue shape feels smooth and cold to the touch',
        'look at the blue circle drawn near the open window',
        'there is a blue circle painted on the old garden gate',
        'she picked up the blue circle and held it to the light',
        'one blue circle sits alone at the corner of the page',
    ],
    ('square', 'red'): [
        'a heavy red square blocks the narrow hallway completely',
        'the red square on the floor is brighter than the others',
        'he placed a red square right beside the wooden door',
        'children gathered around the red square during the game',
        'one red square was hidden under a pile of old books',
        'the large red square casts a shadow across the room',
    ],
    ('triangle', 'green'): [
        'a pointed green triangle stands at the edge of the garden',
        'the green triangle on the map marks the highest hill',
        'she drew a green triangle to show where the path bends',
        'a green triangle appeared above the quiet little house',
        'the teacher held up a green triangle for everyone to see',
        'one green triangle lies between the rocks near the stream',
    ],
    ('circle', 'red'): [
        'a bright red circle hangs above the busy market stall',
        'the red circle on the sign tells drivers to stop here',
        'he noticed a red circle reflected in the still water',
        'one red circle was stamped onto the corner of the letter',
        'the red circle glowed softly as the evening light faded',
        'a red circle marks the spot where the treasure is buried',
    ],
    ('square', 'blue'): [
        'a flat blue square covers the small window completely',
        'the blue square on the screen blinked twice then stopped',
        'she folded the paper into a neat blue square and left',
        'one blue square rests on the shelf beside the radio',
        'the blue square was the only shape he could not move',
        'a blue square appeared in the middle of the quiet scene',
    ],
    ('circle', 'yellow'): [
        'a warm yellow circle rises slowly over the quiet town',
        'the yellow circle on the flag shines in the morning sun',
        'he painted a yellow circle to represent the summer sun',
        'one yellow circle floats gently on the surface of the pond',
        'the yellow circle on her badge caught everyone attention',
        'a yellow circle was drawn around the most important word',
    ],
}
HELD_OUT = {
    ('circle', 'blue'): ['the blue circle near the river looks larger today',
                         'one more blue circle was added to the collection'],
    ('square', 'red'): ['a red square waits patiently beside the old fence',
                        'the red square in her hand was heavier than expected'],
    ('triangle', 'green'): ['a green triangle points toward the distant forest',
                            'the green triangle on the card is easy to spot'],
    ('circle', 'red'): ['the red circle above the door slowly fades away',
                        'a red circle was printed on the cover of the book'],
    ('square', 'blue'): ['the blue square near the lamp is hard to miss',
                         'a blue square lies flat against the cold ground'],
    ('circle', 'yellow'): ['the yellow circle above the hill looks like the sun',
                           'a yellow circle was carved into the wooden frame'],
}

FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co, _) in enumerate(OBJECTS)}
STOP = {'this', 'the', 'is', 'a', 'an', 'on', 'at', 'in', 'of', 'to', 'and', 'was',
        'he', 'she', 'it', 'his', 'her', 'their', 'near', 'over', 'into', 'onto'}


def run(seed=1, scale='small'):
    ov = dict(SCALES[scale].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_698'), scale_name=scale,
                   seed=seed, core_overrides=ov)
    m = c.model; t = 0
    # 学习：每对象 36 拍，每 6 拍换一句真实句子与视觉共现
    for sh, co, cw in OBJECTS:
        audio = AUDIOS[SHAPES.index(sh)]
        sents = CORPUS[(sh, cw)]
        for i in range(36):
            ext = {'vision': FRAMES[(sh, co)], 'audio': audio[i % len(audio)]}
            if i % 6 == 0:
                ext['text'] = sents[(i // 6) % len(sents)]
            m.step(t, ext, credit=0); t += 1
    con = m.contract.concepts()

    def identity_of(oc):
        sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
        if sh is None or co is None:
            return None
        return (sh, int(str(co).split('_')[-1]))

    def evidence(oc, words):
        # 相对显著度（概念内文本证据占比）：绝对共现量让文本总量大的概念垄断检索，
        # 同源核对应看“这个词在该概念文本绑定里有多特异”，与视觉身份的证据量闸
        # 不同——这里只做只读检索度量，不改任何账本状态。
        d = oc.get('raw', {}).get('text', {})
        tot = sum(d.values())
        if tot <= 0:
            return 0.0
        return sum(d.get(w, 0.0) for w in words) / tot

    # 检索判据：同源核对是**合取**——形状名与颜色名证据都要强（取 min），
    # 不是求和 argmax（共享词高频概念会抢走第一名，正是“共享特征指引到同一
    # 权重很正常，关键是按颜色/任务条件分开”的检索口径）。
    def rank(words):
        return sorted(((min(evidence(oc, [words[0]]), evidence(oc, [words[1]])),
                        evidence(oc, words), cid) for cid, oc in con.items()),
                      reverse=True)

    learn_ok = 0
    detail = []
    for sh, co, cw in OBJECTS:
        words = [sh, cw]
        scores = rank(words)
        top_cid = scores[0][2] if scores and scores[0][0] > 0 else None
        hit = top_cid is not None and identity_of(con[top_cid]) == (sh, co)
        learn_ok += int(hit)
        detail.append(((sh, cw), 'hit' if hit else 'miss', round(scores[0][0], 3)))
    ids = [identity_of(oc) for oc in con.values()]
    n_id = len([x for x in ids if x is not None])
    # 保留句式复现：新句式、共享内容词，检索仍应命中；身份不得丢失/重复
    held_ok = 0; bad = []
    for sh, co, cw in OBJECTS:
        audio = AUDIOS[SHAPES.index(sh)]
        for i in range(12):
            ext = {'vision': FRAMES[(sh, co)], 'audio': audio[i % len(audio)]}
            if i % 6 == 0:
                ext['text'] = HELD_OUT[(sh, cw)][(i // 6) % 2]
            m.step(t, ext, credit=0); t += 1
        con = m.contract.concepts()
        scores = sorted(((min(evidence(oc, [sh]), evidence(oc, [cw])),
                          evidence(oc, [sh, cw]), cid) for cid, oc in con.items()),
                        reverse=True)
        top_cid = scores[0][2] if scores and scores[0][0] > 0 else None
        held_ok += int(top_cid is not None and identity_of(con[top_cid]) == (sh, co))
        ids = [identity_of(oc) for oc in con.values()]
        cur = [x for x in ids if x is not None]
        lost = set((s, c) for s, c, _ in OBJECTS) - set(cur)
        dup = len(cur) - len(set(cur))
        if lost or dup:
            bad.append(((sh, cw), sorted(lost), dup))
    # 全新内容词（训练未出现）：证据应接近零，不强行识别
    novel = max((evidence(oc, ['zebra', 'violet']) for oc in con.values()), default=0.0)
    print(f'CORPUS seed={seed} scale={scale} 学习检索={learn_ok}/{len(OBJECTS)} '
          f'保留句式检索={held_ok}/{len(OBJECTS)} 身份={n_id} 复现异常={bad[:3]} '
          f'新词证据={novel:.4f}', flush=True)
    print('  学习检索明细:', detail, flush=True)
    ok = (learn_ok == len(OBJECTS) and held_ok == len(OBJECTS)
          and not bad and novel < 0.01)
    print(f'RESULT real_corpus={"PASS" if ok else "FAIL"}', flush=True)


if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    scale = sys.argv[2] if len(sys.argv) > 2 else 'small'
    run(seed=seed, scale=scale)
