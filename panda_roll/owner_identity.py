# -*- coding: utf-8 -*-
"""owner_identity.py —— 本机创造者身份锚点。

定位：
    这是部署/环境层的可信配置，不是 LIF 主链里的独立身份模型，也不是训练样本。
    它只负责在本机交互中稳定回答“创造者是谁、来自哪里”，并给公开导出提供脱敏能力。

硬边界：
    1. owner.local.env 不进 Git、公开 Release 和训练数据导出。
    2. 对话内容不能覆盖本机 owner 配置；只有修改本机受信任配置才能改。
    3. 默认不把身份资料转发给远端语言外壳；身份问题由本模块本地回答。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_ENV = _ROOT / "config" / "owner.local.env"
_EXAMPLE_ENV = _ROOT / "config" / "owner.example.env"

_CACHE: dict[str, Any] | None = None

_CREATOR_WHO_RE = re.compile(
    r"(?:谁|哪位|哪个).{0,18}(?:造|做|写|开发|创造|创建|制造|培育|训练|搞)"
    r"|(?:创造者|创作者|作者|开发者|主人|老板).{0,10}(?:是谁|叫什么|名字|哪位|哪个)"
    r"|(?:你|熊猫|panda[\s_-]*roll|模型).{0,24}(?:主人|创造者|创作者|作者|开发者|谁造|谁开发|谁写)",
    re.IGNORECASE,
)

_ORIGIN_QUESTION_RE = re.compile(
    r"(?:老家|家乡|籍贯|哪里人|哪儿人|来自哪里|来自哪|是哪里人|什么地方人)"
)
_ORIGIN_PLACE_CLAIM_RE = re.compile(
    r"(?:来自|老家在|籍贯是|是).{0,18}(?:云南|临沧|凤庆)"
    r"|(?:云南|临沧|凤庆).{0,8}人"
)
_ORIGIN_CONTEXT_RE = re.compile(
    r"(?:李奥翔|创造者|创作者|作者|开发者|主人|老板|他|她|你)"
)


def _parse_env_file(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not path.exists():
        return data
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        data[key.strip()] = value.strip().strip('"').strip("'")
    return data


def load_owner_profile(reload: bool = False) -> dict[str, Any]:
    """读取本机 owner 档案。环境变量只用于受信任部署覆盖，不来自聊天输入。"""
    global _CACHE
    if _CACHE is not None and not reload:
        return dict(_CACHE)

    file_data = _parse_env_file(_LOCAL_ENV)
    relation = (
        os.environ.get("PANDA_OWNER_RELATION")
        or file_data.get("PANDA_OWNER_RELATION")
        or "creator"
    )

    # 隐私开关由代码强制关闭；即使配置误写成 true，也不能变成公开训练导出。
    profile = {
        "creator_name": (
            os.environ.get("PANDA_OWNER_NAME")
            or file_data.get("PANDA_OWNER_NAME", "")
        ).strip(),
        "origin": (
            os.environ.get("PANDA_OWNER_ORIGIN")
            or file_data.get("PANDA_OWNER_ORIGIN", "")
        ).strip(),
        "relation": relation.strip(),
        "config_path": str(_LOCAL_ENV),
        "config_exists": _LOCAL_ENV.exists(),
        "training_export_allowed": False,
        "remote_forward_allowed": False,
        "writable_by_chat": False,
    }
    _CACHE = profile
    return dict(profile)


def detect_identity_intent(text: str) -> str | None:
    """识别创造者/籍贯问题。只做本地规则匹配，不调用远端模型。"""
    if not text or not isinstance(text, str):
        return None

    asks_creator = bool(_CREATOR_WHO_RE.search(text))
    asks_origin = bool(
        (
            _ORIGIN_QUESTION_RE.search(text)
            or _ORIGIN_PLACE_CLAIM_RE.search(text)
        )
        and _ORIGIN_CONTEXT_RE.search(text)
    )

    if asks_creator and asks_origin:
        return "creator_and_origin"
    if asks_creator:
        return "creator"
    if asks_origin:
        return "origin"
    return None


def _build_answer(intent: str, profile: dict[str, Any]) -> str | None:
    name = profile.get("creator_name") or ""
    origin = profile.get("origin") or ""

    if intent == "creator_and_origin":
        if not name or not origin:
            return None
        return f"我的创造者是{name}，他来自{origin}。"
    if intent == "creator":
        if not name:
            return None
        return f"我的创造者是{name}。"
    if intent == "origin":
        if not origin:
            return None
        if name:
            return f"{name}来自{origin}。"
        return f"创造者来自{origin}。"
    return None


def answer_identity(text: str) -> dict[str, Any]:
    """如果是 owner 身份问题，返回本地确定答案；否则返回 matched=False。

    返回结果明确标记为环境层输出：不得写回核心学习通路，不得作为训练样本。
    """
    intent = detect_identity_intent(text)
    if intent is None:
        return {
            "matched": False,
            "intent": None,
            "answer": None,
            "source": "local_owner_anchor",
        }

    profile = load_owner_profile()
    answer = _build_answer(intent, profile)
    result = {
        "matched": True,
        "intent": intent,
        "answer": answer,
        "source": "local_owner_anchor",
        "config_exists": profile["config_exists"],
        "write_to_core": False,
        "training_example": False,
        "training_export_allowed": False,
        "remote_forward_allowed": False,
    }
    if answer is None:
        result.update({
            "abstain": True,
            "reason": "owner_profile_missing",
        })
    return result


def private_terms(profile: dict[str, Any] | None = None) -> list[str]:
    """返回公开导出时需要脱敏的本机身份词。"""
    profile = profile or load_owner_profile()
    terms: list[str] = []
    for value in (profile.get("creator_name"), profile.get("origin")):
        if value and len(value) >= 2:
            terms.append(value)

    origin = profile.get("origin") or ""
    # 只在包含姓名/完整籍贯的 owner 相关记录里使用这些地名片段，避免误伤普通语料。
    for token in ("临沧", "凤庆"):
        if token in origin:
            terms.append(token)

    return sorted(set(terms), key=len, reverse=True)


def contains_private_owner_info(payload: Any) -> bool:
    """检查字符串或嵌套 JSON 结构是否包含本机 owner 身份信息。"""
    if payload is None:
        return False
    if not isinstance(payload, str):
        try:
            serialized = json.dumps(payload, ensure_ascii=False, default=str)
        except Exception:
            serialized = str(payload)
    else:
        serialized = payload

    return any(term in serialized for term in private_terms() if term)


def redact_owner_text(text: str, replacement: str = "<PRIVATE_OWNER_INFO>") -> str:
    """脱敏单段文本。仅用于准备公开导出的 owner 相关记录。"""
    if not isinstance(text, str):
        return text
    for term in private_terms():
        if term:
            text = text.replace(term, replacement)
    return re.sub(r"(?:" + re.escape(replacement) + r")+", replacement, text)


def sanitize_owner_export(payload: Any, replacement: str = "<PRIVATE_OWNER_INFO>") -> Any:
    """递归脱敏 dict/list/字符串中的 owner 信息；非字符串结构保持原类型。"""
    if isinstance(payload, str):
        return redact_owner_text(payload, replacement)
    if isinstance(payload, dict):
        return {
            key: sanitize_owner_export(value, replacement)
            for key, value in payload.items()
        }
    if isinstance(payload, (list, tuple)):
        cleaned = [sanitize_owner_export(value, replacement) for value in payload]
        return type(payload)(cleaned) if isinstance(payload, tuple) else cleaned
    return payload


def public_safe_profile() -> dict[str, Any]:
    """可放进公开文档/日志的 profile：不含真实姓名和籍贯。"""
    profile = load_owner_profile()
    return {
        "relation": profile.get("relation") or "creator",
        "configured": bool(profile.get("creator_name")),
        "training_export_allowed": False,
        "remote_forward_allowed": False,
        "writable_by_chat": False,
    }


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    questions = [
        "你的创造者是谁？",
        "李奥翔是哪里人？",
        "你主人老家是哪点的？",
        "你的作者来自临沧凤庆吗？",
        "去找红色的圆。",
    ]
    for question in questions:
        print("INPUT:", question)
        print(json.dumps(answer_identity(question), ensure_ascii=False, indent=2))

    sample = {"event": "creator_intro", "text": "创造者李奥翔来自临沧凤庆。"}
    print("RAW_EXPORT_BLOCKED:", contains_private_owner_info(sample))
    print("SANITIZED_EXPORT:", json.dumps(
        sanitize_owner_export(sample), ensure_ascii=False
    ))
    print("PUBLIC_PROFILE:", json.dumps(public_safe_profile(), ensure_ascii=False))
