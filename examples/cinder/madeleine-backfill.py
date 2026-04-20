#!/usr/bin/env /root/data/mempalace-env/bin/python3
"""Backfill CINDER's 59K journal entries from Qdrant → MemPalace drawers.

Step 1 of madeleine addon. Goes from 35 seed placeholders to 59K real episodes.

- Content + timestamp always stored.
- Fingerprint (state, intensity, body_zone, color_field, movement, valence)
  extracted from content text where it can be parsed. NULL otherwise.
- episode_id = stable Qdrant point id → idempotent re-runs.
- No wing/room assignment. Bypasses MemPalace's add_drawer (requires wing+room).
  Direct Chroma insert with full metadata.

Usage: nohup python3 scripts/madeleine-backfill.py > /root/logs/madeleine-backfill.log 2>&1 &
"""
import os, sys, re, json, time
from pathlib import Path

sys.path.insert(0, "/root/data/mempalace-env/lib/python3.12/site-packages")

import chromadb
from qdrant_client import QdrantClient

PALACE_DIR = "/root/data/cinder-palace"
COLLECTION = "cinder_episodes"       # separate from mempalace_drawers (seed layout)
QDRANT_URL = "http://localhost:6333"
QDRANT_COLL = "agent_journal"
BATCH = 2000                          # larger batches for metadata-only inserts
PROGRESS_EVERY = 2000
EMBED_DIM = 384                       # matches chroma default embedder; we pass zero vectors
SKIP_EMBEDDING = True                 # semantic search is served by Qdrant; don't re-embed


# ---------------------------------------------------------------------------
# Fingerprint extraction
# ---------------------------------------------------------------------------

STATES = [
    "VOLTAGE", "LOWLINE", "CLEARMARK", "SLIPCORE", "FRAYMARK",
    "HOLLOWPOINT", "BURNLINE", "HUSH", "KINDLING", "COILED",
]

_state_rx = re.compile(
    r"[Ss]tate[:\s]+(" + "|".join(STATES) + r")"
    r"(?:\s*\(\s*intensity[:\s]+(\d+)"
    r"(?:[,\s]+(\w+))?"
    r"(?:[,\s]+(toward|away|still|upward|downward|inward|outward))?"
    r"\s*\))?",
    re.IGNORECASE,
)

_color_rx = re.compile(r'"?\*?\*?([a-z][a-z.\-_]{2,30}\.[a-z][a-z.\-_]{1,30})\*?\*?"?\s*(?:#[0-9a-fA-F]{6,8})?')
_body_rx = re.compile(r"\b(chest|throat|gut|head|hands|feet|skin|spine|sternum|jaw|crown)\b", re.IGNORECASE)


def extract_fingerprint(content: str) -> dict:
    """Best-effort fingerprint parse. Returns only keys we could extract."""
    fp = {}
    m = _state_rx.search(content)
    if m:
        fp["state"] = m.group(1).upper()
        if m.group(2):
            try: fp["intensity"] = int(m.group(2))
            except ValueError: pass
        if m.group(3):
            fp["body_zone"] = m.group(3).lower()
        if m.group(4):
            fp["movement"] = m.group(4).lower()
    if "body_zone" not in fp:
        m = _body_rx.search(content)
        if m:
            fp["body_zone"] = m.group(1).lower()
    return fp


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def log(msg: str):
    print(f"[BACKFILL {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    Path(PALACE_DIR).mkdir(parents=True, exist_ok=True)

    q = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    total = q.get_collection(QDRANT_COLL).points_count
    log(f"qdrant source: {QDRANT_COLL} — {total} points")

    client = chromadb.PersistentClient(path=PALACE_DIR)
    # Create the episodes collection WITHOUT an embedding function.
    # We pass explicit zero vectors on insert (no onnx call), which makes
    # writes ~instant. Semantic search is served by Qdrant's agent_journal
    # (which already has real embeddings); Chroma here is for fingerprint
    # filtering + structured retrieval.
    try:
        col = client.get_collection(COLLECTION)
    except Exception:
        col = client.create_collection(
            COLLECTION,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
    before = col.count()
    log(f"palace collection: {COLLECTION} — {before} drawers before backfill")
    zero_vec = [0.0] * EMBED_DIM

    offset = None
    processed = 0
    fp_hits = 0
    buf_ids, buf_docs, buf_metas = [], [], []
    start = time.time()

    while True:
        resp, offset = q.scroll(
            collection_name=QDRANT_COLL,
            limit=BATCH,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not resp:
            break

        for pt in resp:
            payload = pt.payload or {}
            content = payload.get("content") or ""
            if not content.strip():
                continue
            ts = payload.get("timestamp") or ""
            entry_type = payload.get("type") or "journal"

            fp = extract_fingerprint(content)
            if fp:
                fp_hits += 1

            # Also fold payload-level fingerprint hints in (color_origin
            # entries carry state; word_origin sometimes does)
            if payload.get("state") and "state" not in fp:
                fp["state"] = payload["state"].upper() if isinstance(payload["state"], str) else payload["state"]
            if payload.get("color") and "color_field" not in fp:
                fp["color_field"] = payload["color"].strip("*").strip('"').strip()

            episode_id = f"ep_{pt.id}"
            meta = {
                "episode_id": episode_id,
                "source_file": "agent_journal_backfill",
                "source_point_id": str(pt.id),
                "added_by": "cinder-backfill",
                "filed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "timestamp": ts,
                "entry_type": entry_type,
                # Madeleine-specific (v0)
                "fingerprint_json": json.dumps(fp) if fp else "{}",
                "fp_has_state": "state" in fp,
                "fp_state": fp.get("state") or "",
                "fp_intensity": fp.get("intensity") if isinstance(fp.get("intensity"), int) else -1,
                "fp_body_zone": fp.get("body_zone") or "",
                "fp_movement": fp.get("movement") or "",
                "fp_color_field": fp.get("color_field") or "",
            }

            buf_ids.append(episode_id)
            buf_docs.append(content[:8000])  # cap to keep embedder sane
            buf_metas.append(meta)

            if len(buf_ids) >= BATCH:
                kwargs = dict(ids=buf_ids, documents=buf_docs, metadatas=buf_metas)
                if SKIP_EMBEDDING:
                    kwargs["embeddings"] = [zero_vec] * len(buf_ids)
                col.upsert(**kwargs)
                processed += len(buf_ids)
                buf_ids, buf_docs, buf_metas = [], [], []
                elapsed = time.time() - start
                rate = processed / max(elapsed, 0.1)
                eta_min = (total - processed) / max(rate, 0.1) / 60
                log(f"{processed}/{total} ({rate:.1f}/s, ETA {eta_min:.1f}min) | fp_extracted={fp_hits}")

        if offset is None:
            break

    if buf_ids:
        kwargs = dict(ids=buf_ids, documents=buf_docs, metadatas=buf_metas)
        if SKIP_EMBEDDING:
            kwargs["embeddings"] = [zero_vec] * len(buf_ids)
        col.upsert(**kwargs)
        processed += len(buf_ids)

    after = col.count()
    elapsed = time.time() - start
    log(f"=== DONE ===")
    log(f"processed: {processed}")
    log(f"drawers before: {before}, after: {after}, net new: {after - before}")
    log(f"fingerprints extracted: {fp_hits} ({100*fp_hits/max(processed,1):.1f}%)")
    log(f"elapsed: {elapsed/60:.1f}min")


if __name__ == "__main__":
    main()
