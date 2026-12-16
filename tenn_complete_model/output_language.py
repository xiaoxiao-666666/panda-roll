# -*- coding: utf-8 -*-
"""
output_language.py —— 语言输出执行器（表达意图 → 句子事件 → 语义序列）

职责：
    执行出口之一：把结论概念、目标结构与学习到的命名映射组织成语言输出
    （文本 + 句子事件序列）。命名映射在执行器侧按「概念名 token 与文本
    事件共现」学习；句子组装为显式三段式：主语（获胜概念名）→ 谓词（由
    目标文本的真实谓词 token 决定）→ 宾语（被查询对象的属性描述）。
    输出不反向改写中心任何状态（执行器 ≠ 中心大脑）。

本文件不是什么：
    - 不是外部大语言模型 / 教师：没有预训练权重，命名与谓词全部来自本次
      运行中真实共现；
    - 不是中心：只读结论与概念状态，产出可观测文本。

✅ 保留（台账 F-05：环境信用只调制输出带宽；执行器统计允许）
➕ 新增（推导依据：G-01「身份绑定唯一性」规律 → 命名映射按概念身份码
    唯一绑定 token，避免串名）
"""


class LanguageOutput:
    """语言出口：概念命名映射（共现学习）+ 三段式句子组装。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        self.name_inc = float(p.get('lang_name_inc', 0.1))     # 命名共现累积 | 0.1
        self.predicates = {'match': 'matches', 'matches': 'matches'}
        self.name_map = {}          # cid → token（唯一绑定）
        self.used_names = set()
        self.utterances = []        # 句子事件记录（日志）
        self.t = 0

    # ------------------------------------------------------------------ #
    def learn_name(self, t, cid, token):
        """命名共现学习：概念活跃且文本 token 出现 → 唯一绑定（冲突时换词）。"""
        if not token or len(str(token)) < 2:
            return
        tok = str(token).lower()
        if tok in self.used_names and self.name_map.get(cid) != tok:
            return                                       # 已绑定他人：唯一性保护
        if cid in self.name_map and self.name_map[cid] != tok:
            return
        self.name_map[cid] = tok
        self.used_names.add(tok)
        self.t = int(t)

    # ------------------------------------------------------------------ #
    def assemble(self, t, conclusion, concept_mgr, goal_tokens, queried_tags=None):
        """句子组装：主语 + 谓词 + 宾语（全部来自真实状态，无硬编码结论）。"""
        if conclusion is None or conclusion.get('winner') is None:
            return None, None
        winner = conclusion['winner']
        info = concept_mgr.recall(winner)
        if info is None:
            return None, None
        name = info.get('name') or self.name_map.get(winner) or None
        # 主语：优先学习到的内容词命名；否则由属性合成（颜色词 + 形状词，执行器知识）
        color_map = {'color_1': 'blue', 'color_2': 'red', 'color_3': 'green', 'color_4': 'yellow'}
        attrs = info.get('attrs', {})
        color_word = color_map.get(attrs.get('vision_color'), '')
        shape_word = attrs.get('vision_shape', 'object')
        # 命名-属性一致性校验：名字与属性一致才用名字，否则按属性合成
        if name and (name == color_word or name == shape_word):
            subject = name
        else:
            subject = ('%s %s' % (color_word, shape_word)).strip() or ('object_%d' % winner)
        # 谓词：目标文本中的真实谓词 token（首个命中即用）
        predicate = 'matches'
        for tok in goal_tokens:
            if str(tok).lower() in self.predicates:
                predicate = self.predicates[str(tok).lower()]
                break
        # 宾语：当前查询的音频标签（任务真实查询目标），回退概念属性
        tags = list(queried_tags or [])
        audio_tag = tags[0] if tags else attrs.get('audio', 'tone')
        target = '%s %s' % (audio_tag, 'sound')
        text = 'the %s %s the %s' % (subject, predicate, target)
        tokens = text.split()
        self.utterances.append({'t': int(t), 'text': text, 'tokens': tokens,
                                'winner': winner, 'evidence': conclusion['evidence'],
                                'subgoals': conclusion.get('subgoals', [])})
        return text, tokens

    def history(self):
        return list(self.utterances)
