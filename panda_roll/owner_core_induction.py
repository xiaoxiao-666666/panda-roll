# -*- coding: utf-8 -*-
"""owner_core_induction.py —— 创造者身份的本地主链诱导/巩固脚本。

为什么不是旁路身份头：
    本脚本不新建分类器、不直接写概念关系、不手改突触矩阵。它把 owner.local.env
    中的身份资料编码成“文本命名事件 + 稳定本地感知锚点”，沿既有
    perception/L0 → LIF 主链 → 概念绑定/资格迹/重放通路输入；正反馈只使用架构
    已有的二元 credit 环境信号。

    视觉/音频锚点不是身份分类头，而是前端编码层的稳定“名片/声音”共现信号，
    作用类似教一个新词时同时给出稳定字形或声音；深层仍然只有原 LIF 主链。

隐私边界：
    - 真实姓名/籍贯只在本机运行时读取，不写进源码、公开文档或 Git。
    - 产物默认落在 outputs/owner_identity/（outputs/ 已被 .gitignore 忽略）。
    - 这些事件是部署者私有交互历史，不是公开训练集，不允许导出到公开仓库。

运行：
    cd panda_roll
    python owner_core_induction.py --cycles 2
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from train_curriculum import (  # noqa: E402
    Curriculum,
    REPLAY_COURSE,
    _make_frame,
    _make_tone,
)
from owner_identity import answer_identity, load_owner_profile  # noqa: E402

OUT_DIR = os.path.join(HERE, "outputs", "owner_identity")
PLACE_TOKENS = ("云南", "临沧", "凤庆")

# 私有身份事件的稳定前端锚点：仅用于让文本词在纯文本课程之外有可复现的共现对象。
# 选 quad/color_4 与主课程常见圆/方/三角区分；它不携带公开身份明文。
OWNER_FRAME = _make_frame([("quad", 4, 8, 8, 5)])
OWNER_TONE = _make_tone(520.0)


def _origin_tokens(origin: str) -> list[str]:
    return [tok for tok in PLACE_TOKENS if tok in (origin or "")]


def identity_phrases(profile: dict) -> list[str]:
    """稳定短句：姓名—创造者关系、姓名—籍贯分别共现。

    中文整词保留为一个 token；英文关系词只是前端编码槽位，不是独立模型。
    """
    name = profile.get("creator_name") or ""
    places = " ".join(_origin_tokens(profile.get("origin") or ""))
    relation = profile.get("relation") or "creator"
    phrases = [
        f"owner {relation} name {name}",
        f"{name} hometown {places}".strip(),
    ]
    cleaned = []
    for phrase in phrases:
        phrase = re.sub(r"\s+", " ", phrase).strip()
        if name and phrase:
            cleaned.append(phrase)
    return cleaned


def _concept_text(oc: dict) -> tuple[set[str], set[str]]:
    """返回 (直接命名词, 共现证据词)。"""
    direct = set()
    attrs_text = (oc.get("attrs") or {}).get("text")
    if attrs_text:
        direct.add(str(attrs_text))

    consolidated = oc.get("text_consolidated") or {}
    if consolidated.get("token"):
        direct.add(str(consolidated["token"]))

    evidence = set()
    raw_text = ((oc.get("raw") or {}).get("text") or {})
    if isinstance(raw_text, dict):
        evidence.update(str(k) for k in raw_text.keys())
    return direct, evidence


def _text_cooccurrence(text_encoder, terms: list[str]) -> dict:
    """只读前端共现账本：把锚点通道反查成 token，便于控制台核验。"""
    anchor_to_token = {}
    for tok in getattr(text_encoder, "token_vecs", {}):
        try:
            anchor_to_token[int(text_encoder._anchor_of(tok))] = tok
        except Exception:
            continue

    out = {}
    vectors = getattr(text_encoder, "token_vecs", {})
    for term in terms:
        vec = vectors.get(term)
        if vec is None:
            continue
        neighbors = []
        for channel, weight in enumerate(vec):
            if float(weight) > 0:
                neighbor = anchor_to_token.get(int(channel))
                if neighbor and neighbor != term:
                    neighbors.append((neighbor, round(float(weight), 4)))
        out[term] = sorted(neighbors, key=lambda x: (-x[1], x[0]))[:8]
    return out


def snapshot(outer, terms: list[str]) -> dict:
    contract = outer.contract
    cm = contract.concept_mgr()
    inner = contract.model
    text_encoder = inner.perception.text

    hits = []
    for cid, oc in sorted(cm.concepts.items()):
        direct_tokens, evidence_tokens = _concept_text(oc)
        direct_matched = sorted(t for t in terms if t and t in direct_tokens)
        evidence_matched = sorted(t for t in terms if t and t in evidence_tokens)
        if direct_matched or evidence_matched:
            hits.append({
                "cid": cid,
                "name": oc.get("name"),
                "direct_terms": direct_matched,
                "evidence_terms": evidence_matched,
                "members": len(oc.get("cluster_ids") or ()),
                "active": round(float(oc.get("active", 0.0)), 4),
                "attrs_text": (oc.get("attrs") or {}).get("text"),
                "consolidated": oc.get("text_consolidated") or {},
                "text_evidence": ((oc.get("raw") or {}).get("text") or {}),
            })

    return {
        "t": int(getattr(outer, "t", 0)),
        "n_concepts": len(cm.concepts),
        "n_named": sum(1 for oc in cm.concepts.values() if oc.get("name")),
        "text_tokens": sorted(text_encoder.token_vecs.keys()),
        "n_text_tokens": len(text_encoder.token_vecs),
        "cooccurrence": _text_cooccurrence(text_encoder, terms),
        "identity_concept_hits": hits,
    }


def _modality_l0_pulses(inner, modality: str) -> int:
    events = [e for e in inner.perception.step_events
              if e.get("modality") == modality]
    if not events:
        return 0
    try:
        return int(sum(inner.perception.events_to_l0(events).values()))
    except Exception:
        return len(events)


def expose_phrase(cur: Curriculum, phrase: str, steps: int, cue_every: int,
                  credit: int) -> dict:
    outer = cur.model
    inner = outer.contract.model
    counts = {"text_events": 0, "text_l0": 0, "vision_l0": 0, "audio_l0": 0}
    credit_steps = 0

    for i in range(steps):
        # 稳定多模态共现：视觉/音频锚点每拍存在，文本按课程节奏命名。
        ext = {
            "vision": OWNER_FRAME,
            "audio": OWNER_TONE[i % len(OWNER_TONE)],
        }
        step_credit = 0
        if i % cue_every == 0:
            ext["text"] = phrase
            # 与课程口径一致：环境信用只在本段末尾作用于近期资格迹，不逐拍撒奖励。
            if i >= steps - cue_every:
                step_credit = int(credit)
                credit_steps += 1

        outer.step(cur.t, ext, credit=step_credit)
        cur.t += 1

        events = inner.perception.step_events
        counts["text_events"] += sum(1 for e in events if e.get("modality") == "text")
        counts["text_l0"] += _modality_l0_pulses(inner, "text")
        counts["vision_l0"] += _modality_l0_pulses(inner, "vision")
        counts["audio_l0"] += _modality_l0_pulses(inner, "audio")

    return {
        "phrase": phrase,
        "steps": steps,
        "credit_steps": credit_steps,
        **counts,
    }


def silence_window(cur: Curriculum) -> int:
    """复用课程既有无输入静默巩固窗；不新增学习规则。"""
    steps = int(cur.silence_steps)
    for _ in range(steps):
        cur.model.step(cur.t, {}, credit=0)
        cur.t += 1
    return steps


def cross_modal_recall(outer, terms: list[str]) -> dict:
    """只读跨模态账本：文本 token 是否能召回同一感知锚点。"""
    xm = getattr(outer, "xm", None)
    if xm is None:
        return {"available": False}

    results = {}
    for term in terms:
        try:
            value, cid, score = xm.translate("text", term, "shape")
            results[term] = {
                "value": str(value),
                "cid": None if cid is None else int(cid),
                "score": round(float(score), 4),
            }
        except Exception as exc:
            results[term] = {"error": type(exc).__name__}
    return {"available": True, "translate_to_shape": results}


def grounding_reactivation(cur: Curriculum, terms: list[str],
                           steps: int = 12) -> dict:
    """不给文本，只复现私有感知锚点，检查主链概念是否重新激活并带身份证据。"""
    outer = cur.model
    cm = outer.contract.concept_mgr()
    for i in range(steps):
        ext = {"vision": OWNER_FRAME,
               "audio": OWNER_TONE[i % len(OWNER_TONE)]}
        outer.step(cur.t, ext, credit=0)
        cur.t += 1

    active = list(cm.active_concepts())
    active_hits = []
    for cid in active:
        oc = cm.concepts.get(cid) or {}
        direct, evidence = _concept_text(oc)
        direct_matched = sorted(t for t in terms if t in direct)
        evidence_matched = sorted(t for t in terms if t in evidence)
        if direct_matched or evidence_matched:
            active_hits.append({
                "cid": cid,
                "name": oc.get("name"),
                "direct_terms": direct_matched,
                "evidence_terms": evidence_matched,
            })
    return {"steps": steps, "active_cids": active, "identity_hits": active_hits}


def run(cycles: int, steps_per_phrase: int, cue_every: int,
        credit: int, seed: int) -> dict:
    profile = load_owner_profile()
    name = profile.get("creator_name") or ""
    origin = profile.get("origin") or ""
    if not name or not origin:
        raise SystemExit("缺少 PANDA_OWNER_NAME / PANDA_OWNER_ORIGIN，请先配置 config/owner.local.env")

    places = _origin_tokens(origin)
    terms = [name] + places
    phrases = identity_phrases(profile)
    os.makedirs(OUT_DIR, exist_ok=True)

    overrides = dict(REPLAY_COURSE)
    overrides["ts_enabled"] = False
    cur = Curriculum(
        out_dir=OUT_DIR,
        scale_name="small",
        seed=seed,
        core_overrides=overrides,
    )
    outer = cur.model

    before = snapshot(outer, terms)
    exposure_log = []
    silence_total = 0

    print("=" * 72)
    print("PRIVATE OWNER CORE INDUCTION — 仅本机，不进入公开训练导出")
    print("core_terms=%s" % terms)
    print("phrases=%s" % phrases)
    print("=" * 72)

    for cycle in range(1, int(cycles) + 1):
        for phrase in phrases:
            stat = expose_phrase(cur, phrase, steps_per_phrase, cue_every, credit)
            exposure_log.append({"cycle": cycle, **stat})
            print("cycle=%d phrase=%s text_events=%d text_l0=%d vision_l0=%d "
                  "audio_l0=%d credit_steps=%d"
                  % (cycle, phrase, stat["text_events"], stat["text_l0"],
                     stat["vision_l0"], stat["audio_l0"], stat["credit_steps"]))
            silence_total += silence_window(cur)
            print("  silence_replay=%d t=%d" % (cur.silence_steps, cur.t))

    after_training = snapshot(outer, terms)

    # 先保存训练后的核心状态，再做会继续推进动力学的复现探针。
    checkpoint = os.path.join(OUT_DIR, "owner_conditioned_small.pkl")
    with open(checkpoint, "wb") as f:
        pickle.dump({
            "model": outer,
            "t": cur.t,
            "private": True,
            "training_export_allowed": False,
            "kind": "owner_core_induction",
        }, f, protocol=4)

    xm_recall = cross_modal_recall(outer, terms)
    reactivation = grounding_reactivation(cur, terms)
    after_probe = snapshot(outer, terms)

    direct_hits = [h for h in after_training["identity_concept_hits"]
                   if h.get("direct_terms")]
    evidence_hits = after_training["identity_concept_hits"]
    name_recall = (xm_recall.get("translate_to_shape", {}).get(name) or {})
    name_score = float(name_recall.get("score") or 0.0)
    reactivation_ok = bool(reactivation.get("identity_hits"))

    # 这是工程绑定判据，不宣称模型已经理解籍贯的社会含义。
    binding_pass = bool(
        direct_hits
        and name in after_training.get("text_tokens", [])
        and name_score > 0.0
        and reactivation_ok
    )

    report = {
        "private": True,
        "training_export_allowed": False,
        "remote_forward_allowed": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "cycles": int(cycles),
        "steps_per_phrase": int(steps_per_phrase),
        "cue_every": int(cue_every),
        "credit": int(credit),
        "silence_steps_total": silence_total,
        "total_steps": cur.t,
        "terms": terms,
        "phrases": phrases,
        "exposure": exposure_log,
        "before": before,
        "after_training": after_training,
        "cross_modal_recall": xm_recall,
        "grounding_reactivation": reactivation,
        "after_probe": after_probe,
        "binding_pass": binding_pass,
        "checkpoint": checkpoint,
    }

    report_path = os.path.join(OUT_DIR, "owner_core_induction_latest.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    events_path = os.path.join(OUT_DIR, "owner_identity_events.jsonl")
    with open(events_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ts": report["created_at"],
            "kind": "owner_core_induction",
            "t": cur.t,
            "cycles": int(cycles),
            "binding_pass": binding_pass,
            "direct_hits": len(direct_hits),
            "evidence_hits": len(evidence_hits),
            "reactivation_ok": reactivation_ok,
            "checkpoint": os.path.basename(checkpoint),
            "report": os.path.basename(report_path),
            "training_export_allowed": False,
        }, ensure_ascii=False) + "\n")

    print("-" * 72)
    print("concepts: %d -> %d；text_tokens: %d -> %d"
          % (before["n_concepts"], after_training["n_concepts"],
             before["n_text_tokens"], after_training["n_text_tokens"]))
    print("direct_hits=%d evidence_hits=%d reactivation=%s"
          % (len(direct_hits), len(evidence_hits),
             "PASS" if reactivation_ok else "WEAK"))
    for hit in after_training.get("identity_concept_hits") or []:
        if hit.get("direct_terms") or hit.get("evidence_terms"):
            print("HIT cid=%s name=%s direct=%s evidence=%s consolidated=%s"
                  % (hit["cid"], hit["name"], hit.get("direct_terms"),
                     hit.get("evidence_terms"), hit.get("consolidated")))
    print("xm_recall=%s" % json.dumps(xm_recall, ensure_ascii=False))
    print("reactivation_hits=%s"
          % json.dumps(reactivation.get("identity_hits"), ensure_ascii=False))
    print("BINDING=%s" % ("PASS" if binding_pass else "PARTIAL/FAIL"))
    print("checkpoint=%s" % checkpoint)
    print("report=%s" % report_path)
    return report


def query_core(question: str, checkpoint_path: str) -> dict:
    """本机问答：确定答案来自受信 owner 配置，同时只读附核心绑定证据。

    不把问题再灌进模型、不触发学习；输出层读取核心概念账本与跨模态召回结果。
    """
    answer = answer_identity(question)
    if not answer.get("matched"):
        print("INPUT:", question)
        print("NOT_OWNER_INTENT")
        return answer

    profile = load_owner_profile()
    terms = [profile.get("creator_name") or ""] + _origin_tokens(profile.get("origin") or "")
    terms = [t for t in terms if t]

    with open(checkpoint_path, "rb") as f:
        data = pickle.load(f)
    outer = data["model"]

    snap = snapshot(outer, terms)
    recall = cross_modal_recall(outer, terms)
    hits = snap.get("identity_concept_hits") or []
    top = hits[0] if hits else None

    result = {
        **answer,
        "core_source": "private_lif_concept_checkpoint",
        "core_checkpoint": checkpoint_path,
        "core_saved_t": data.get("t"),
        "core_cid": None if top is None else top.get("cid"),
        "core_direct_terms": None if top is None else top.get("direct_terms"),
        "core_evidence_terms": None if top is None else top.get("evidence_terms"),
        "core_recall": recall.get("translate_to_shape", {}),
        "training_export_allowed": False,
    }

    print("INPUT:", question)
    print("OUTPUT:", answer.get("answer"))
    print("CORE_EVIDENCE:", json.dumps({
        "saved_t": result["core_saved_t"],
        "cid": result["core_cid"],
        "direct": result["core_direct_terms"],
        "evidence": result["core_evidence_terms"],
        "recall": result["core_recall"],
    }, ensure_ascii=False))
    return result


def inspect_checkpoint(checkpoint_path: str) -> dict:
    """新进程加载私有 checkpoint，只读核验身份绑定是否随模型持久化。"""
    profile = load_owner_profile()
    terms = [profile.get("creator_name") or ""] + _origin_tokens(profile.get("origin") or "")
    terms = [t for t in terms if t]

    with open(checkpoint_path, "rb") as f:
        data = pickle.load(f)
    outer = data["model"]

    snap = snapshot(outer, terms)
    recall = cross_modal_recall(outer, terms)
    result = {
        "checkpoint": checkpoint_path,
        "saved_t": data.get("t"),
        "private": data.get("private"),
        "training_export_allowed": data.get("training_export_allowed"),
        "snapshot": snap,
        "cross_modal_recall": recall,
    }

    print("=" * 72)
    print("PRIVATE OWNER CHECKPOINT INSPECT")
    print("saved_t=%s concepts=%s text_tokens=%s"
          % (data.get("t"), snap["n_concepts"], snap["n_text_tokens"]))
    for hit in snap.get("identity_concept_hits") or []:
        print("HIT cid=%s name=%s direct=%s evidence=%s consolidated=%s"
              % (hit["cid"], hit["name"], hit.get("direct_terms"),
                 hit.get("evidence_terms"), hit.get("consolidated")))
    print("xm_recall=%s" % json.dumps(recall, ensure_ascii=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true",
                    help="只加载并核验已保存的私有身份 checkpoint")
    ap.add_argument("--query", default=None,
                    help="加载 checkpoint，回答一个创造者身份问题并附核心证据")
    ap.add_argument("--checkpoint", default=os.path.join(
        OUT_DIR, "owner_conditioned_small.pkl"))
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--steps-per-phrase", type=int, default=36)
    ap.add_argument("--cue-every", type=int, default=3)
    ap.add_argument("--credit", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()
    if args.query:
        query_core(args.query, args.checkpoint)
    elif args.inspect:
        inspect_checkpoint(args.checkpoint)
    else:
        run(args.cycles, args.steps_per_phrase, args.cue_every,
            args.credit, args.seed)


if __name__ == "__main__":
    main()
