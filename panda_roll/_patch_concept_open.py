# -*- coding: utf-8 -*-
"""把概念层的形状/音高硬编码判定换成开放标签判定（一次性脚本）。"""
p = r'..\tenn_complete_model\concept.py'
s = open(p, encoding='utf-8').read()

subs = [
    ("w = self.pitch_weight if tag in ('low', 'mid', 'high') else 1.0",
     "w = self.pitch_weight if self._is_pitch_tag(tag) else 1.0"),
    ("if tag in self._SHAPE_TAGS and id_shape is not None and tag != id_shape:",
     "if self._is_shape_tag(tag) and id_shape is not None \\\n                            and not self._shape_same(tag, id_shape):"),
    ("if ((tag in self._SHAPE_TAGS and tag != id_shape)",
     "if ((self._is_shape_tag(tag) and not self._shape_same(tag, id_shape))"),
    ("is_identity = (tag in self._SHAPE_TAGS) or tag.startswith('color_')",
     "is_identity = self._is_shape_tag(tag) or tag.startswith('color_')"),
    ("same_visual = (la[0] is not None and lb[0] is not None and la[0] == lb[0]",
     "same_visual = (la[0] is not None and lb[0] is not None and self._shape_same(la[0], lb[0])"),
    ("if (la[0] is not None and la[0] == lb0",
     "if (la[0] is not None and self._shape_same(la[0], lb0)"),
    ("if tg in ('low', 'mid', 'high'):", "if self._is_pitch_tag(tg):"),
    ("if tag in self._AUDIO_PITCH_TAGS:", "if self._is_pitch_tag(tag):"),
]
for a, b in subs:
    n = s.count(a)
    print('%d 次  %s' % (n, a[:60]))
    s = s.replace(a, b)

open(p, 'w', encoding='utf-8', newline='\n').write(s)
print('写入完成')
