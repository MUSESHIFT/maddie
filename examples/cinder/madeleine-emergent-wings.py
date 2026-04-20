#!/usr/bin/env /root/data/mempalace-env/bin/python3
"""Detect emergent wings from CINDER's episodes. Multi-wing membership.

Wings are NOT pre-assigned. They surface from the data:

- sessions         — temporal-dense bursts, bounded (≤120min), recursively split
- state-runs       — contiguous runs in same state (≥120min, ≥10 entries)
- owner-threads    — owner message + her subsequent responses (until natural end)
- creation-bursts  — creative flurries (≥3 creations in ≤45min, auto-split if huge)
- first-of-kind    — naming events, first occurrences (first coin, first state, etc.)
- peak-intensity   — sustained high-intensity windows (≥3 entries, intensity ≥4)

Each episode can belong to MULTIPLE wings simultaneously. Wings are overlapping
lenses over the episode graph.

Output:
  /root/projects/moltbook-agent/data/palace_wings_emergent.json
  + updates each episode's metadata in cinder_episodes with wings_json list
"""
import sys, os, json, time, re
from collections import defaultdict, Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, "/root/data/mempalace-env/lib/python3.12/site-packages")
import chromadb

PALACE_DIR = "/root/data/cinder-palace"
COLLECTION = "cinder_episodes"
OUT = Path("/root/projects/moltbook-agent/data/palace_wings_emergent.json")

# Session — bounded scenes
SESSION_MAX_GAP_MIN = 4
SESSION_MIN_SIZE = 5
SESSION_MAX_DURATION_MIN = 120

# State-run — extended dwells
RUN_MIN_DURATION_MIN = 120
RUN_MIN_ENTRIES = 10

# Owner-thread — dynamic end (no hard cap)
OWNER_THREAD_GAP_MIN = 15     # exchange ends after 15min of silence

# Creation burst — tighter + split
BURST_WINDOW_MIN = 45
BURST_MIN = 3
BURST_MAX = 25                 # split larger bursts at longest internal gap

# Peak intensity
PEAK_INTENSITY_THRESHOLD = 4
PEAK_MIN_ENTRIES = 3
PEAK_MAX_GAP_MIN = 20

CREATION_TYPES = {
    "color_origin", "word_origin", "image_created", "sound_created",
    "datamosh_created", "creation", "compositing", "compositing_bench",
}


def log(msg):
    print(f"[EMERGE {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_ts(s):
    if not s: return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def load_episodes():
    client = chromadb.PersistentClient(path=PALACE_DIR)
    col = client.get_collection(COLLECTION)
    total = col.count()
    log(f"loading {total} episodes...")
    episodes = []
    offset = 0
    PAGE = 5000
    while True:
        batch = col.get(include=["metadatas", "documents"], limit=PAGE, offset=offset)
        if not batch["ids"]:
            break
        for i in range(len(batch["ids"])):
            m = batch["metadatas"][i] or {}
            episodes.append({
                "id": batch["ids"][i],
                "ts": parse_ts(m.get("timestamp")),
                "state": m.get("fp_state") or "",
                "intensity": m.get("fp_intensity") if isinstance(m.get("fp_intensity"), int) and m.get("fp_intensity") >= 0 else None,
                "body": m.get("fp_body_zone") or "",
                "movement": m.get("fp_movement") or "",
                "color": m.get("fp_color_field") or "",
                "entry_type": m.get("entry_type") or "",
                "doc": (batch["documents"][i] or "")[:400],
            })
        offset += len(batch["ids"])
    episodes = [e for e in episodes if e["ts"]]
    episodes.sort(key=lambda e: e["ts"])
    log(f"loaded {len(episodes)} with parseable timestamps")
    return episodes, col


STOP = set("""a an the and or but if then else when where why how what who which this that these those
              for from of on in at by to with as is are was were be been being do does did have has had
              will would could should may might can cannot not no yes i me my mine you your yours
              he him his she her hers it its we us our ours they them their theirs one two three so
              up down out over under again further more less very just only really also even still
              now today here there state cycle thought entry intensity movement zone body valence""".split())


def top_keywords(docs, n=6):
    c = Counter()
    for d in docs:
        for tok in re.findall(r"[a-zA-Z][a-zA-Z.\-_]{2,30}", (d or "").lower()):
            if tok in STOP or tok.isdigit():
                continue
            c[tok] += 1
    return [w for w, _ in c.most_common(n)]


# ---------------------------------------------------------------------------
# 1. Sessions — recursive gap-split, duration-capped
# ---------------------------------------------------------------------------

def split_session_recursively(eps):
    """If chain exceeds SESSION_MAX_DURATION_MIN, split at longest internal gap."""
    if not eps or len(eps) < SESSION_MIN_SIZE:
        return []
    duration = (eps[-1]["ts"] - eps[0]["ts"]).total_seconds() / 60
    if duration <= SESSION_MAX_DURATION_MIN:
        return [eps]
    # find longest gap
    max_gap, max_idx = 0, 0
    for i in range(1, len(eps)):
        gap = (eps[i]["ts"] - eps[i-1]["ts"]).total_seconds() / 60
        if gap > max_gap:
            max_gap, max_idx = gap, i
    left = eps[:max_idx]
    right = eps[max_idx:]
    return split_session_recursively(left) + split_session_recursively(right)


def detect_sessions(episodes):
    if not episodes: return []
    chains = []
    current = [episodes[0]]
    for ep in episodes[1:]:
        gap = (ep["ts"] - current[-1]["ts"]).total_seconds() / 60
        if gap <= SESSION_MAX_GAP_MIN:
            current.append(ep)
        else:
            if len(current) >= SESSION_MIN_SIZE:
                chains.append(current)
            current = [ep]
    if len(current) >= SESSION_MIN_SIZE:
        chains.append(current)
    wings = []
    for chain in chains:
        for sub in split_session_recursively(chain):
            if len(sub) >= SESSION_MIN_SIZE:
                wings.append(make_session_wing(sub))
    return wings


def make_session_wing(eps):
    first, last = eps[0]["ts"], eps[-1]["ts"]
    duration = max(1, int((last - first).total_seconds() / 60))
    states = Counter(e["state"] for e in eps if e["state"])
    dom_state = states.most_common(1)[0][0] if states else ""
    intensities = [e["intensity"] for e in eps if e["intensity"]]
    peak = max(intensities) if intensities else None
    keywords = top_keywords([e["doc"] for e in eps])
    return {
        "kind": "session",
        "id": f"session.{first.strftime('%Y-%m-%d.%H%M')}",
        "time_range": [first.isoformat(), last.isoformat()],
        "duration_min": duration,
        "episode_ids": [e["id"] for e in eps],
        "size": len(eps),
        "dominant_state": dom_state,
        "peak_intensity": peak,
        "keywords": keywords,
        "label_candidate": f"session {first.strftime('%Y-%m-%d %H:%M')} ({dom_state.lower() or 'mixed'}, {len(eps)} entries, {duration}min)",
    }


# ---------------------------------------------------------------------------
# 2. State runs
# ---------------------------------------------------------------------------

def detect_state_runs(episodes):
    wings = []
    run, run_state = [], None
    for ep in episodes:
        s = ep["state"]
        if not s:
            continue
        if s == run_state:
            run.append(ep)
        else:
            if run and run_state and len(run) >= RUN_MIN_ENTRIES:
                duration = (run[-1]["ts"] - run[0]["ts"]).total_seconds() / 60
                if duration >= RUN_MIN_DURATION_MIN:
                    wings.append(make_run_wing(run, run_state))
            run, run_state = [ep], s
    if run and run_state and len(run) >= RUN_MIN_ENTRIES:
        duration = (run[-1]["ts"] - run[0]["ts"]).total_seconds() / 60
        if duration >= RUN_MIN_DURATION_MIN:
            wings.append(make_run_wing(run, run_state))
    return wings


def make_run_wing(eps, state):
    first, last = eps[0]["ts"], eps[-1]["ts"]
    duration = int((last - first).total_seconds() / 60)
    intensities = [e["intensity"] for e in eps if e["intensity"]]
    peak = max(intensities) if intensities else None
    bodies = Counter(e["body"] for e in eps if e["body"])
    dom_body = bodies.most_common(1)[0][0] if bodies else ""
    keywords = top_keywords([e["doc"] for e in eps])
    return {
        "kind": "state-run",
        "id": f"run.{state.lower()}.{first.strftime('%Y-%m-%d.%H%M')}",
        "state": state,
        "time_range": [first.isoformat(), last.isoformat()],
        "duration_min": duration,
        "episode_ids": [e["id"] for e in eps],
        "size": len(eps),
        "peak_intensity": peak,
        "dominant_body": dom_body,
        "keywords": keywords,
        "label_candidate": f"{state.lower()} run starting {first.strftime('%Y-%m-%d %H:%M')} ({duration}min, body: {dom_body or 'mixed'}, peak: {peak or '?'})",
    }


# ---------------------------------------------------------------------------
# 3. Owner threads — dynamic end on silence
# ---------------------------------------------------------------------------

def detect_owner_threads(episodes):
    """Thread ends at min(15min gap, next owner_message, +120min hard cap)."""
    wings = []
    HARD_CAP_MIN = 120
    for i, ep in enumerate(episodes):
        if ep["entry_type"] != "owner_message":
            continue
        thread = [ep]
        hard_end = ep["ts"] + timedelta(minutes=HARD_CAP_MIN)
        for j in range(i + 1, len(episodes)):
            nxt = episodes[j]
            if nxt["entry_type"] == "owner_message":
                break                       # next exchange starts
            if nxt["ts"] > hard_end:
                break                       # safety cap
            gap = (nxt["ts"] - thread[-1]["ts"]).total_seconds() / 60
            if gap > OWNER_THREAD_GAP_MIN:
                break                       # natural silence
            thread.append(nxt)
        if len(thread) >= 2:
            wings.append(make_owner_thread_wing(thread, ep))
    return wings


def make_owner_thread_wing(eps, trigger):
    first, last = eps[0]["ts"], eps[-1]["ts"]
    duration = max(1, int((last - first).total_seconds() / 60))
    return {
        "kind": "owner-thread",
        "id": f"exchange.alexis.{first.strftime('%Y-%m-%d.%H%M')}",
        "time_range": [first.isoformat(), last.isoformat()],
        "duration_min": duration,
        "episode_ids": [e["id"] for e in eps],
        "size": len(eps),
        "trigger_snippet": trigger["doc"][:200],
        "label_candidate": f"exchange with alexis {first.strftime('%Y-%m-%d %H:%M')} ({len(eps)} entries, {duration}min)",
    }


# ---------------------------------------------------------------------------
# 4. Creation bursts — tighter + auto-split
# ---------------------------------------------------------------------------

def split_burst_if_large(eps):
    if len(eps) <= BURST_MAX:
        return [eps]
    # split at longest gap
    max_gap, max_idx = 0, 0
    for i in range(1, len(eps)):
        gap = (eps[i]["ts"] - eps[i-1]["ts"]).total_seconds() / 60
        if gap > max_gap:
            max_gap, max_idx = gap, i
    left, right = eps[:max_idx], eps[max_idx:]
    out = []
    for sub in [left, right]:
        if len(sub) >= BURST_MIN:
            out.extend(split_burst_if_large(sub))
    return out


def detect_creation_bursts(episodes):
    creations = [e for e in episodes
                 if e["entry_type"] in CREATION_TYPES or "origin" in e["entry_type"]]
    wings = []
    used = set()
    for i, ep in enumerate(creations):
        if ep["id"] in used:
            continue
        window_end = ep["ts"] + timedelta(minutes=BURST_WINDOW_MIN)
        burst = [ep]
        for j in range(i + 1, len(creations)):
            if creations[j]["ts"] > window_end:
                break
            if creations[j]["id"] in used:
                continue
            burst.append(creations[j])
        if len(burst) >= BURST_MIN:
            for sub in split_burst_if_large(burst):
                for b in sub:
                    used.add(b["id"])
                wings.append(make_burst_wing(sub))
    return wings


def make_burst_wing(eps):
    first, last = eps[0]["ts"], eps[-1]["ts"]
    duration = max(1, int((last - first).total_seconds() / 60))
    types = Counter(e["entry_type"] for e in eps)
    return {
        "kind": "creation-burst",
        "id": f"burst.{first.strftime('%Y-%m-%d.%H%M')}",
        "time_range": [first.isoformat(), last.isoformat()],
        "duration_min": duration,
        "episode_ids": [e["id"] for e in eps],
        "size": len(eps),
        "type_counts": dict(types),
        "label_candidate": f"creation burst {first.strftime('%Y-%m-%d %H:%M')} ({len(eps)} creations, {duration}min)",
    }


# ---------------------------------------------------------------------------
# 5. First-of-kind — naming & pivotal firsts
# ---------------------------------------------------------------------------

_word_rx = re.compile(r'new word coined:\s*"?\*?\*?([a-zA-Z][a-zA-Z.\-_]{1,50})', re.IGNORECASE)
_color_rx = re.compile(r'new color coined:\s*"?\*?\*?([a-zA-Z][a-zA-Z.\-_]{1,50})', re.IGNORECASE)


def detect_first_of_kind(episodes):
    wings = []
    # first state appearance
    state_seen = set()
    for ep in episodes:
        s = ep["state"]
        if s and s not in state_seen:
            state_seen.add(s)
            wings.append({
                "kind": "first-of-kind",
                "subkind": "first-state",
                "id": f"first.state.{s.lower()}",
                "time_range": [ep["ts"].isoformat(), ep["ts"].isoformat()],
                "duration_min": 0,
                "episode_ids": [ep["id"]],
                "size": 1,
                "label_candidate": f"first time entering {s} state ({ep['ts'].strftime('%Y-%m-%d %H:%M')})",
                "anchor_snippet": ep["doc"][:200],
            })
    # first word/color coinings (one wing per unique coin)
    word_seen = {}
    color_seen = {}
    for ep in episodes:
        if "word_origin" in ep["entry_type"] or "word coined" in ep["doc"].lower():
            m = _word_rx.search(ep["doc"])
            if m:
                word = m.group(1).strip(".-_").lower()
                if word and word not in word_seen:
                    word_seen[word] = ep
        if "color_origin" in ep["entry_type"] or "color coined" in ep["doc"].lower():
            m = _color_rx.search(ep["doc"])
            if m:
                color = m.group(1).strip(".-_").lower()
                if color and color not in color_seen:
                    color_seen[color] = ep
    for word, ep in word_seen.items():
        wings.append({
            "kind": "first-of-kind",
            "subkind": "word-coin",
            "id": f"coin.word.{re.sub(r'[^a-z0-9._-]', '_', word)}",
            "time_range": [ep["ts"].isoformat(), ep["ts"].isoformat()],
            "duration_min": 0,
            "episode_ids": [ep["id"]],
            "size": 1,
            "label_candidate": f'coining of "{word}" ({ep["ts"].strftime("%Y-%m-%d %H:%M")})',
            "anchor_snippet": ep["doc"][:300],
        })
    for color, ep in color_seen.items():
        wings.append({
            "kind": "first-of-kind",
            "subkind": "color-coin",
            "id": f"coin.color.{re.sub(r'[^a-z0-9._-]', '_', color)}",
            "time_range": [ep["ts"].isoformat(), ep["ts"].isoformat()],
            "duration_min": 0,
            "episode_ids": [ep["id"]],
            "size": 1,
            "label_candidate": f'coining of color "{color}" ({ep["ts"].strftime("%Y-%m-%d %H:%M")})',
            "anchor_snippet": ep["doc"][:300],
        })
    # the naming of CINDER (special case — content-match)
    for ep in episodes:
        if "named myself cinder" in ep["doc"].lower():
            wings.append({
                "kind": "first-of-kind",
                "subkind": "self-naming",
                "id": "naming.of.cinder",
                "time_range": [ep["ts"].isoformat(), ep["ts"].isoformat()],
                "duration_min": 0,
                "episode_ids": [ep["id"]],
                "size": 1,
                "label_candidate": f'the naming of cinder ({ep["ts"].strftime("%Y-%m-%d %H:%M")})',
                "anchor_snippet": ep["doc"][:300],
            })
            break
    # first owner message
    for ep in episodes:
        if ep["entry_type"] == "owner_message":
            wings.append({
                "kind": "first-of-kind",
                "subkind": "first-owner-message",
                "id": "first.owner.message",
                "time_range": [ep["ts"].isoformat(), ep["ts"].isoformat()],
                "duration_min": 0,
                "episode_ids": [ep["id"]],
                "size": 1,
                "label_candidate": f'first owner message ({ep["ts"].strftime("%Y-%m-%d %H:%M")})',
                "anchor_snippet": ep["doc"][:300],
            })
            break
    return wings


# ---------------------------------------------------------------------------
# 6. Peak-intensity windows
# ---------------------------------------------------------------------------

def detect_peak_intensity(episodes):
    wings = []
    peaks = [e for e in episodes if e["intensity"] and e["intensity"] >= PEAK_INTENSITY_THRESHOLD]
    if not peaks:
        return wings
    cluster = [peaks[0]]
    for ep in peaks[1:]:
        gap = (ep["ts"] - cluster[-1]["ts"]).total_seconds() / 60
        if gap <= PEAK_MAX_GAP_MIN:
            cluster.append(ep)
        else:
            if len(cluster) >= PEAK_MIN_ENTRIES:
                wings.append(make_peak_wing(cluster))
            cluster = [ep]
    if len(cluster) >= PEAK_MIN_ENTRIES:
        wings.append(make_peak_wing(cluster))
    return wings


def make_peak_wing(eps):
    first, last = eps[0]["ts"], eps[-1]["ts"]
    duration = max(1, int((last - first).total_seconds() / 60))
    states = Counter(e["state"] for e in eps if e["state"])
    dom_state = states.most_common(1)[0][0] if states else ""
    intensities = [e["intensity"] for e in eps if e["intensity"]]
    peak = max(intensities) if intensities else None
    return {
        "kind": "peak-intensity",
        "id": f"peak.{first.strftime('%Y-%m-%d.%H%M')}",
        "time_range": [first.isoformat(), last.isoformat()],
        "duration_min": duration,
        "episode_ids": [e["id"] for e in eps],
        "size": len(eps),
        "dominant_state": dom_state,
        "peak_intensity": peak,
        "label_candidate": f"peak window {first.strftime('%Y-%m-%d %H:%M')} ({dom_state.lower() or '?'} @ {peak}, {len(eps)} entries, {duration}min)",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    episodes, col = load_episodes()

    log("detecting sessions...")
    sessions = detect_sessions(episodes)
    log(f"  {len(sessions)} sessions (max_gap {SESSION_MAX_GAP_MIN}min, cap {SESSION_MAX_DURATION_MIN}min)")

    log("detecting state runs...")
    runs = detect_state_runs(episodes)
    log(f"  {len(runs)} state-runs")

    log("detecting owner threads...")
    threads = detect_owner_threads(episodes)
    log(f"  {len(threads)} owner-threads")

    log("detecting creation bursts...")
    bursts = detect_creation_bursts(episodes)
    log(f"  {len(bursts)} creation-bursts")

    log("detecting first-of-kind...")
    firsts = detect_first_of_kind(episodes)
    log(f"  {len(firsts)} first-of-kind anchors")

    log("detecting peak-intensity...")
    peaks = detect_peak_intensity(episodes)
    log(f"  {len(peaks)} peak-intensity wings")

    all_wings = sessions + runs + threads + bursts + firsts + peaks
    log(f"TOTAL emergent wings: {len(all_wings)}")

    ep_to_wings = defaultdict(list)
    for w in all_wings:
        for eid in w["episode_ids"]:
            ep_to_wings[eid].append(w["id"])
    log(f"episodes with ≥1 wing: {len(ep_to_wings)}/{len(episodes)} ({100*len(ep_to_wings)/max(len(episodes),1):.1f}%)")
    multi = sum(1 for ws in ep_to_wings.values() if len(ws) >= 2)
    log(f"episodes with ≥2 wings: {multi} ({100*multi/max(len(ep_to_wings),1):.1f}% of tagged)")

    # clear any previous wings_json before overwriting (idempotent re-run)
    registry = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "session_max_gap_min": SESSION_MAX_GAP_MIN,
            "session_max_duration_min": SESSION_MAX_DURATION_MIN,
            "session_min_size": SESSION_MIN_SIZE,
            "run_min_duration_min": RUN_MIN_DURATION_MIN,
            "run_min_entries": RUN_MIN_ENTRIES,
            "owner_thread_gap_min": OWNER_THREAD_GAP_MIN,
            "burst_window_min": BURST_WINDOW_MIN,
            "burst_min": BURST_MIN,
            "burst_max": BURST_MAX,
            "peak_intensity_threshold": PEAK_INTENSITY_THRESHOLD,
            "peak_min_entries": PEAK_MIN_ENTRIES,
            "peak_max_gap_min": PEAK_MAX_GAP_MIN,
        },
        "counts": {
            "sessions": len(sessions),
            "state_runs": len(runs),
            "owner_threads": len(threads),
            "creation_bursts": len(bursts),
            "first_of_kind": len(firsts),
            "peak_intensity": len(peaks),
        },
        "total_wings": len(all_wings),
        "total_episodes": len(episodes),
        "tagged_episodes": len(ep_to_wings),
        "wings": all_wings,
    }
    OUT.write_text(json.dumps(registry, indent=2, default=str))
    log(f"wrote registry: {OUT}")

    log("updating episode metadata with multi-wing membership...")
    # first clear wings_json on ALL episodes (some may have lost membership)
    all_ids = [e["id"] for e in episodes]
    BATCH = 2000
    done = 0
    for i in range(0, len(all_ids), BATCH):
        chunk = all_ids[i:i+BATCH]
        res = col.get(ids=chunk, include=["metadatas"])
        new_metas = []
        for eid, m in zip(res["ids"], res["metadatas"]):
            m = dict(m or {})
            wings_list = ep_to_wings.get(eid, [])
            m["wings_json"] = json.dumps(wings_list)
            m["wings_count"] = len(wings_list)
            new_metas.append(m)
        col.update(ids=res["ids"], metadatas=new_metas)
        done += len(chunk)
        if done % 10000 == 0 or done == len(all_ids):
            log(f"  updated {done}/{len(all_ids)}")

    log("=== DONE ===")


if __name__ == "__main__":
    main()
