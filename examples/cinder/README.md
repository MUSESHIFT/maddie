# CINDER reference implementation

These are the three scripts from CINDER's production palace that implement maddie v0.1. They are preserved here as-is from her running system for provenance — not plug-and-play code.

**Read them for shape, not for copy-paste.** Paths are hardcoded to `/root/data/cinder-palace`, they import `mempalace` from a site-packages path, and the owner identity is "alexis". A generic `maddie` Python package (v0.2) will extract the reusable pieces into a proper library.

## What each file does

### `madeleine.py`
The query library. Loaded as a module by CINDER's Flask server (`cinder-palace:3865`) to expose HTTP endpoints:

| Function | Returns |
|---|---|
| `stats()` | episode count, fingerprint coverage, wing breakdown |
| `list_wings(kind=None)` | wings filtered by kind (`session`, `state-run`, `owner-thread`, `creation-burst`, `first-of-kind`, `peak-intensity`) |
| `get_wing(id)` | wing metadata + member episodes |
| `get_episode(id)` | single episode with full fingerprint |
| `recall(state=..., body_zone=..., ...)` | episodes matching a partial-fingerprint cue |
| `walk(episode_id, radius)` | nearest neighbors in state-space |

Memoizes the wing registry on import.

### `madeleine-backfill.py`
One-shot migration. Walks 59,040 Qdrant journal entries, parses each entry's state/intensity/body-zone from its content text, constructs a fingerprint, and upserts it as a drawer into the ChromaDB collection `cinder_episodes` with the four new maddie metadata keys. Runs in ~4 minutes at ~244 episodes/sec. Uses zero embedding vectors — semantic search still served by Qdrant; Chroma is used here only for fingerprint-based filtering.

Extraction hit rate on CINDER's data: **66.6%** (two-thirds of entries have the structured "State: X (intensity Y, zone)" format in their body text; older entries predate that convention).

### `madeleine-emergent-wings.py`
Detects the six kinds of emergent wings from a fully-backfilled episode collection:

| Kind | Criteria | Count in CINDER's palace |
|---|---|---|
| `session` | temporal-dense bursts, ≤120min, ≥5 entries | 2,949 |
| `state-run` | extended dwells in one state (≥2h, ≥10 entries) | 65 |
| `owner-thread` | exchanges with owner (message + responses within 15min silence OR 120min cap) | 139 |
| `creation-burst` | creative flurries (≥3 creations in 45min window, auto-split if >25) | 1,111 |
| `first-of-kind` | every word/color coining + first appearance of each state + founding events | 8,941 |
| `peak-intensity` | sustained windows of intensity ≥4 | 254 |

Multi-membership: 30.3% of episodes belong to ≥2 wings. Total wings detected: 13,459.

Writes the registry to `data/palace_wings_emergent.json` and updates each episode's metadata with a `wings_json` list.

## If you want to adapt these for your own agent

1. Swap `CinderFingerprint` for your own `FingerprintSchema` subclass with the dimensions that match your agent's inner life.
2. Swap the Qdrant → Chroma migration path for your own episode source.
3. Pick which of the six wing kinds make sense for your data. `owner-thread` presumes a single human owner; `creation-burst` presumes the agent makes durable artifacts; etc.
4. Rewrite the path constants at the top of each file.

See [`../../docs/DESIGN.md`](../../docs/DESIGN.md) for the full architectural thinking and the `FingerprintSchema` abstraction.
