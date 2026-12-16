# -*- coding: utf-8 -*-
"""language_shell.py —— 语言外壳（不碰主链）

分工（这是本文件唯一的存在理由）：
    核心（TENN）：感知 → 概念 → 决策 → 动作。只认结构化参数（颜色编号 / 形状名）。
    外壳（本文件）：自然语言 ⇄ 结构化参数的翻译器。

红线（不可妥协）：
    1. 外壳只做翻译。读核心状态、产出目标参数，**绝不写任何突触权重、不改
       ``act_w`` / ``act_ctx``、不进闸门**。决策权始终在本地脉冲闸门。
    2. 外壳的输出**不进核心的学习通路**：翻译结果只作为「外部输入」进感知层，
       和摄像头/麦克风同地位；核心的表征生长仍然只由环境事件的脉冲共现驱动。
    3. 翻译失败一律弃权（返回 None），绝不硬猜一个目标；远端/本地模型都不可用时
       降级到本地规则并标 ``degraded=True`` + 原因，不假装成功。

三条通路（优先级从高到低）：
    RemoteShell（DeepSeek 远端，本机代理 127.0.0.1:8787，OpenAI 兼容）
      → OllamaShell（本机 ollama qwen3，离线）
      → 规则解析（纯正则/词典，无模型）
"""
import json
import os
import re
import urllib.error
import urllib.request

SHAPE_CN = {'圆': 'circle', '圆形': 'circle', 'circle': 'circle',
            '方': 'square', '方形': 'square', '正方形': 'square', 'square': 'square',
            '三角': 'triangle', '三角形': 'triangle', 'triangle': 'triangle',
            '菱形': 'diamond', 'diamond': 'diamond'}
COLOR_CN = {'红': 1, '红色': 1, '1': 1,
            '绿': 2, '绿色': 2, '2': 2,
            '蓝': 3, '蓝色': 3, '3': 3,
            '黄': 4, '黄色': 4, '4': 4}
COLOR_NAME = {1: '红', 2: '绿', 3: '蓝', 4: '黄'}
SHAPE_NAME_CN = {'circle': '圆', 'square': '方', 'triangle': '三角', 'diamond': '菱形'}

_PARSE_SYSTEM = (
    '你是一个指令翻译器。把用户的话翻译成 JSON，只输出 JSON，不要解释。'
    '可用键：color（颜色编号，1红 2绿 3蓝 4黄，没有就 null）、'
    'shape（circle/square/triangle/diamond，没有就 null）。'
    '示例输入“去找红色的圆” → {"color":1,"shape":"circle"}'
    '如果这句话里没有可执行的目标（比如闲聊），输出 {"color":null,"shape":null}。')


def _extract_json(text):
    if not text:
        return None
    m = re.search(r'\{[^{}]*\}', text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _norm(got, colors):
    """模型给的 JSON → 规范化 (color, shape)；任一不合法就置 None（弃权）。"""
    color = got.get('color')
    shape = got.get('shape')
    if isinstance(color, str):
        color = COLOR_CN.get(color.strip()) or COLOR_CN.get(color.strip()[:1])
    if color is not None:
        try:
            color = int(color)
        except Exception:
            color = None
    if shape is not None:
        shape = SHAPE_CN.get(str(shape).strip().lower(), None)
    if color is not None and color not in tuple(colors):
        color = None
    return color, shape


def rule_parse(text, degraded=True, reason=None):
    """纯规则兜底：词典命中即取，什么都没命中就返回 None（弃权）。"""
    color = None
    shape = None
    for k, v in COLOR_CN.items():
        if k in text:
            color = v
            break
    for k, v in SHAPE_CN.items():
        if k in text:
            shape = v
            break
    out = {'color': color, 'shape': shape, 'degraded': degraded,
           'raw': '', 'source': 'rule'}
    if reason:
        out['error'] = reason
    return out


def _describe_ok(text, facts):
    """叙述必须逐项对上本地事实；缺任一已给硬锚点就降级。

    目标色、到达状态、步数、概念数均由本地状态产生。只沾到一个词不算合格，
    例如把 4 步说成 9 步、把红色说成蓝色都必须拒绝，不能冒充成功叙述。
    """
    if not text or len(text) < 4:
        return False
    m = re.search(r'目标颜色=([^；]+)', facts)
    if m and m.group(1) not in text:
        return False
    if '到达=是' in facts and not any(k in text for k in ('已到', '到达', '抵达')):
        return False
    if '到达=否' in facts and not any(k in text for k in ('没到', '未到', '未达', '尚未')):
        return False
    for key in ('步数', '概念数'):
        m = re.search(key + r'=(\d+)', facts)
        if m and not re.search(r'(?<!\d)' + re.escape(m.group(1)) + r'(?!\d)', text):
            return False
    if '弃权=是' in facts and not any(k in text for k in ('弃', '没', '无')):
        return False
    return True


class RemoteShell:
    """远端语言外壳：走本机 DeepSeek 代理的 OpenAI 兼容接口。

    远端只做「句子的句法/指代解析」，不做任何记忆写入、不参与核心学习。
    代理不可用直接抛异常，由 ShellChain 决定降级到哪一层。
    """

    def __init__(self, model=None, host=None, timeout=60, api_key=None):
        self.model = model or os.environ.get('PANDA_LANGUAGE_MODEL', 'deepseek-flash')
        self.host = (host or os.environ.get(
            'PANDA_LANGUAGE_GATEWAY_URL', 'http://127.0.0.1:8787')).rstrip('/')
        self.timeout = timeout
        self.api_key = api_key or os.environ.get(
            'PANDA_LANGUAGE_API_KEY', 'sk-local-proxy')
        self.last_model = model   # 实际响应模型（不用请求名冒充真实模型）

    def _chat(self, system, user, temperature=0.0, max_tokens=200):
        payload = {
            'model': self.model,
            'stream': False,
            'temperature': temperature,
            'max_tokens': max_tokens,
            'messages': [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user},
            ],
        }
        req = urllib.request.Request(
            self.host + '/v1/chat/completions',
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json',
                     'Authorization': 'Bearer ' + self.api_key})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            body = json.loads(r.read().decode('utf-8'))
        msg = ((body.get('choices') or [{}])[0].get('message') or {})
        self.last_model = body.get('model') or self.model
        return msg.get('content') or ''

    def warmup(self):
        try:
            self._chat('你是回声器。', 'ok', max_tokens=8)
            return True
        except Exception:
            return False

    def parse(self, text, colors=(1, 2, 3, 4)):
        raw = self._chat(_PARSE_SYSTEM, text)
        got = _extract_json(raw)
        if got is None:
            raise ValueError('remote_no_json')
        color, shape = _norm(got, colors)
        return {'color': color, 'shape': shape, 'degraded': False,
                'raw': raw, 'source': 'remote', 'model': self.last_model}

    def describe(self, state):
        facts = OllamaShell._facts(state)
        system = ('你是一个状态叙述器。根据给定事实说一句中文，20 字以内，'
                  '直接给那句话，不要解释、不要思考过程。'
                  '不要编造事实里没有的东西。')
        out = self._chat(system, facts, max_tokens=300).strip().strip('"').strip()
        out = out.splitlines()[-1].strip() if out else ''
        if not _describe_ok(out, facts):
            raise ValueError('remote_bad_describe')
        return {'text': out, 'degraded': False, 'source': 'remote',
                'model': self.last_model}


class OllamaShell:
    """本地语言外壳（离线兜底）：ollama qwen3 系列。"""

    def __init__(self, model='qwen3:1.7b', host='http://127.0.0.1:11434', timeout=180):
        self.model = model
        self.host = host.rstrip('/')
        self.timeout = timeout

    # ---------------------------------------------------------------- #
    def warmup(self):
        """预先加载模型，避免第一次正式调用被冷启动超时误判成"不可用"。"""
        try:
            self._chat('你是回声器。', 'ok', temperature=0.0)
            return True
        except Exception:
            return False

    def _chat(self, system, user, temperature=0.0):
        payload = {
            'model': self.model,
            'stream': False,
            'options': {'temperature': temperature, 'num_predict': 200},
            'messages': [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user},
            ],
        }
        req = urllib.request.Request(
            self.host + '/api/chat',
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            body = json.loads(r.read().decode('utf-8'))
        return (body.get('message') or {}).get('content', '')

    # ---------------------------------------------------------------- #
    def parse(self, text, colors=(1, 2, 3, 4)):
        """自然语言指令 → {'color': int|None, 'shape': str|None}。

        翻译失败一律返回 None（弃权），绝不硬猜一个目标出来。
        """
        system = _PARSE_SYSTEM
        raw = ''
        try:
            raw = self._chat(system, text)
            got = _extract_json(raw)
        except Exception as e:
            # 模型不可用不等于不能翻译：退回本地规则，但明确标注降级与原因
            return rule_parse(text, degraded=True,
                              reason='ollama_unavailable:%s' % type(e).__name__)
        if got is None:
            # 模型没给合法 JSON → 本地规则兜底（明确标注降级）
            return rule_parse(text, degraded=True, reason='ollama_no_json')
        color, shape = _norm(got, colors)
        return {'color': color, 'shape': shape, 'degraded': False,
                'raw': raw, 'source': 'ollama'}

    def _rule_parse(self, text, degraded=True):
        return rule_parse(text, degraded=degraded)

    @staticmethod
    def _extract_json(text):
        return _extract_json(text)

    # ---------------------------------------------------------------- #
    def describe(self, state):
        """核心状态 → 一句自然语言。只读，不改任何权重。"""
        facts = self._facts(state)
        system = ('你是一个状态叙述器。根据给定事实说一句中文，20 字以内，'
                  '直接给那句话，不要解释、不要思考过程。'
                  '不要编造事实里没有的东西。')
        try:
            out = self._chat(system, facts).strip()
            out = out.strip('"').strip()
            if out and _describe_ok(out, facts):
                return {'text': out, 'degraded': False, 'source': 'ollama'}
            raise ValueError('bad_describe')
        except Exception:
            return {'text': facts, 'degraded': True, 'source': 'rule'}

    @staticmethod
    def _facts(state):
        parts = []
        if state.get('target_color') is not None:
            parts.append('目标颜色=%s' % COLOR_NAME.get(state['target_color'], '?'))
        if state.get('reached') is not None:
            parts.append('到达=%s' % ('是' if state['reached'] else '否'))
        if state.get('steps') is not None:
            parts.append('步数=%d' % state['steps'])
        if state.get('concepts') is not None:
            parts.append('概念数=%d' % state['concepts'])
        if state.get('abstain'):
            parts.append('弃权=是（无匹配概念）')
        return '；'.join(parts) if parts else '无状态'


class ShellChain:
    """三级降级链：远端 → 本机 ollama → 规则。对外只暴露 parse / describe。

    每次调用都记录 `source`（真正回答了的那一层）与 `degraded` 原因，
    调用方可据此判断"这轮的语言是不是在裸奔"，而不是让它静默降级。
    """

    def __init__(self, remote=True, ollama=True, ollama_model='qwen3:1.7b',
                 remote_model='deepseek-flash', timeout=60):
        self.remote = RemoteShell(model=remote_model, timeout=timeout) if remote else None
        self.ollama = OllamaShell(model=ollama_model) if ollama else None
        self.calls = []          # [(kind, source, ok)]  可观测的调用台账
        self.last_error = None

    def warmup(self):
        got = []
        if self.remote is not None:
            got.append(('remote', self.remote.warmup()))
        if self.ollama is not None:
            got.append(('ollama', self.ollama.warmup()))
        return dict(got)

    def parse(self, text, colors=(1, 2, 3, 4)):
        # 1) 远端
        if self.remote is not None:
            try:
                out = self.remote.parse(text, colors)
                self.calls.append(('parse', 'remote', True))
                return out
            except Exception as e:
                self.last_error = 'remote:%s' % type(e).__name__
                self.calls.append(('parse', 'remote', False))
        # 2) 本机 ollama（它自己的规则兜底也算这一层）
        if self.ollama is not None:
            try:
                out = self.ollama.parse(text, colors)
                self.calls.append(('parse', 'ollama', True))
                return out
            except Exception as e:
                self.last_error = 'ollama:%s' % type(e).__name__
                self.calls.append(('parse', 'ollama', False))
        # 3) 纯规则
        self.calls.append(('parse', 'rule', True))
        return rule_parse(text, degraded=True, reason=self.last_error)

    def describe(self, state):
        if self.remote is not None:
            try:
                out = self.remote.describe(state)
                self.calls.append(('describe', 'remote', True))
                return out
            except Exception as e:
                self.last_error = 'remote:%s' % type(e).__name__
                self.calls.append(('describe', 'remote', False))
        if self.ollama is not None:
            try:
                out = self.ollama.describe(state)
                self.calls.append(('describe', 'ollama', True))
                return out
            except Exception as e:
                self.last_error = 'ollama:%s' % type(e).__name__
                self.calls.append(('describe', 'ollama', False))
        self.calls.append(('describe', 'rule', True))
        return {'text': OllamaShell._facts(state), 'degraded': True, 'source': 'rule'}

    def summary(self):
        by = {}
        for kind, src, ok in self.calls:
            key = '%s:%s' % (kind, src)
            by[key] = by.get(key, 0) + (1 if ok else 0)
        return {'calls': len(self.calls), 'by': by, 'last_error': self.last_error}