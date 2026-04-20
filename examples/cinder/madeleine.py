"""madeleine — episodic-memory queries over cinder_episodes.

Shared library backing both the HTTP endpoints (cinder-palace/server.py)
and the MCP tools (cinder-mcp/server.js via HTTP).

Uses wings registry at data/palace_wings_emergent.json + cinder_episodes
Chroma collection at /root/data/cinder-palace.
"""
import os
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, Any

import chromadb

PALACE_DIR = "/root/data/cinder-palace"
COLLECTION = "cinder_episodes"
WINGS_REGISTRY = Path("/root/projects/moltbook-agent/data/palace_wings_emergent.json")

_client = None
_col = None
_wings_cache: Optional[dict] = None
_wings_mtime: Optional[float] = None


def _collection():
    global _client, _col
    if _col is None:
        _client = chromadb.PersistentClient(path=PALACE_DIR)
        _col = _client.get_collection(COLLECTION)
    return _col


def _wings():
    """Memoized wing registry, reloads on file change."""
    global _wings_cache, _wings_mtime
    try:
        mtime = WINGS_REGISTRY.stat().st_mtime
    except FileNotFoundError:
        return {"wings": [], "counts": {}, "total_wings": 0, "total_episodes": 0, "tagged_episodes": 0}
    if _wings_cache is None or _wings_mtime != mtime:
        _wings_cache = json.loads(WINGS_REGISTRY.read_text())
        _wings_mtime = mtime
    return _wings_cache


def _summarize_wing(w: dict) -> dict:
    return {
        "id": w["id"],
        "kind": w["kind"],
        "label": w.get("label_candidate"),
        "size": w["size"],
        "duration_min": w.get("duration_min"),
        "time_range": w.get("time_range"),
        "keywords": w.get("keywords", []),
        "subkind": w.get("subkind"),
    }


def _format_episode(res, i, snippet_len: int = 600) -> dict:
    m = res["metadatas"][i] or {}
    wings_json = m.get("wings_json") or "[]"
    try:
        wings_list = json.loads(wings_json)
    except Exception:
        wings_list = []
    return {
        "id": res["ids"][i],
        "timestamp": m.get("timestamp"),
        "state": m.get("fp_state") or None,
        "intensity": m.get("fp_intensity") if isinstance(m.get("fp_intensity"), int) and m.get("fp_intensity") >= 0 else None,
        "body_zone": m.get("fp_body_zone") or None,
        "movement": m.get("fp_movement") or None,
        "color_field": m.get("fp_color_field") or None,
        "entry_type": m.get("entry_type"),
        "content": (res["documents"][i] or "")[:snippet_len],
        "wings": wings_list,
    }


def stats() -> dict:
    col = _collection()
    reg = _wings()
    return {
        "total_episodes": col.count(),
        "total_wings": reg.get("total_wings", 0),
        "tagged_episodes": reg.get("tagged_episodes", 0),
        "wings_by_kind": reg.get("counts", {}),
        "thresholds": reg.get("thresholds", {}),
        "generated_at": reg.get("generated_at"),
    }


def list_wings(kind: Optional[str] = None, limit: int = 50) -> list[dict]:
    reg = _wings()
    wings = reg.get("wings", [])
    if kind:
        wings = [w for w in wings if w["kind"] == kind]
    wings = sorted(wings, key=lambda w: -w["size"])
    return [_summarize_wing(w) for w in wings[:limit]]


def get_wing(wing_id: str, episode_limit: int = 30) -> Optional[dict]:
    reg = _wings()
    target = next((w for w in reg.get("wings", []) if w["id"] == wing_id), None)
    if not target:
        return None
    out = _summarize_wing(target)
    for k in ("state", "dominant_state", "dominant_body", "peak_intensity",
              "trigger_snippet", "anchor_snippet", "type_counts"):
        if k in target:
            out[k] = target[k]
    # episodes
    ep_ids = target.get("episode_ids", [])[:episode_limit]
    if ep_ids:
        col = _collection()
        res = col.get(ids=ep_ids, include=["metadatas", "documents"])
        out["episodes"] = [_format_episode(res, i, snippet_len=300) for i in range(len(res["ids"]))]
        out["total_episodes"] = len(target.get("episode_ids", []))
    return out


def get_episode(episode_id: str) -> Optional[dict]:
    col = _collection()
    res = col.get(ids=[episode_id], include=["metadatas", "documents"])
    if not res["ids"]:
        return None
    return _format_episode(res, 0, snippet_len=8000)


def recall(
    state: Optional[str] = None,
    body_zone: Optional[str] = None,
    intensity_min: Optional[int] = None,
    entry_type: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    text_contains: Optional[str] = None,
    limit: int = 10,
) -> list[dict]:
    """Cue-based pattern completion. Any combination of fingerprint filters.

    NOTE: this is partial-fingerprint match (the Proust cue). Not a
    semantic search. For content-similarity, MemPalace's /search still works.
    """
    col = _collection()
    clauses = []
    if state:
        clauses.append({"fp_state": state.upper()})
    if body_zone:
        clauses.append({"fp_body_zone": body_zone.lower()})
    if intensity_min is not None:
        clauses.append({"fp_intensity": {"$gte": int(intensity_min)}})
    if entry_type:
        clauses.append({"entry_type": entry_type})
    if since:
        clauses.append({"timestamp": {"$gte": since}})
    if until:
        clauses.append({"timestamp": {"$lte": until}})

    kwargs: dict[str, Any] = {
        "include": ["metadatas", "documents"],
        "limit": min(int(limit), 50),
    }
    if len(clauses) == 1:
        kwargs["where"] = clauses[0]
    elif len(clauses) > 1:
        kwargs["where"] = {"$and": clauses}
    if text_contains:
        kwargs["where_document"] = {"$contains": text_contains}

    res = col.get(**kwargs)
    return [_format_episode(res, i) for i in range(len(res["ids"]))]


def walk(episode_id: str, radius: int = 10) -> dict:
    """Associative walk. Blend: (1) episodes in shared wings, (2) episodes
    near in time with same state+body. Weighted sum.
    """
    source = get_episode(episode_id)
    if not source:
        return {"error": "episode not found", "episode_id": episode_id}

    reg = _wings()
    wing_map = {w["id"]: w for w in reg.get("wings", [])}
    scores: dict[str, int] = {}

    # 1) shared wings — weight 3
    for wid in source.get("wings") or []:
        w = wing_map.get(wid)
        if not w:
            continue
        for eid in w.get("episode_ids", [])[:40]:
            if eid == episode_id:
                continue
            scores[eid] = scores.get(eid, 0) + 3

    # 2) state + body + ±12h — weight 1 per match
    col = _collection()
    if source.get("state"):
        clauses = [{"fp_state": source["state"]}]
        if source.get("body_zone"):
            clauses.append({"fp_body_zone": source["body_zone"]})
        where = {"$and": clauses} if len(clauses) > 1 else clauses[0]
        res = col.get(where=where, limit=100, include=["metadatas"])
        try:
            t0 = datetime.fromisoformat((source.get("timestamp") or "").replace("Z", "+00:00"))
        except Exception:
            t0 = None
        for i, eid in enumerate(res["ids"]):
            if eid == episode_id:
                continue
            if not t0:
                continue
            ts = (res["metadatas"][i] or {}).get("timestamp") or ""
            try:
                t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                if abs((t - t0).total_seconds()) < 12 * 3600:
                    scores[eid] = scores.get(eid, 0) + 1
            except Exception:
                continue

    top = sorted(scores.items(), key=lambda kv: -kv[1])[: int(radius)]
    if not top:
        return {"source": source, "neighbors": []}

    ids = [eid for eid, _ in top]
    weight_map = dict(top)
    res = col.get(ids=ids, include=["metadatas", "documents"])
    neighbors = []
    for i in range(len(res["ids"])):
        ep = _format_episode(res, i, snippet_len=300)
        ep["walk_score"] = weight_map.get(ep["id"], 0)
        neighbors.append(ep)
    neighbors.sort(key=lambda e: -e["walk_score"])
    return {"source": source, "neighbors": neighbors}
