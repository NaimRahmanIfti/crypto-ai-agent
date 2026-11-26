"""Append-only local RSS evidence, not a historical news vendor or alpha test.

NewsEvidence.record(items, received_at=...) accepts the actual network receipt
clock captured by news._rss; never pass publication time or import/cache time as
an earlier receipt. Omitting received_at records observation NOW. first_seen_at
means first observation in THIS archive, not first public arrival. Missing prior
history stays missing. as_of(cutoff) returns the last observed revision by that
cutoff; report() exposes coverage and the prerequisites for a paired ablation.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

LIMITATIONS = [
    "First seen is local observation, not first public arrival; no historical first-seen backfill.",
    "RSS polling is incomplete and delayed; coverage bounds do not establish continuous coverage.",
    "Publisher timestamps and source labels are unverified; source tiers are heuristics.",
    "Entity matching is query/substring based, not validated entity resolution.",
    "Stable source plus GUID/link identifies revisions; changed IDs can split stories. Title dedup is heuristic.",
    "No article fact-checking, event-surprise data, or news alpha is established.",
]


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def _timestamp(value):
    try:
        v = float(value)
        return v if math.isfinite(v) and v > 0 else None
    except (TypeError, ValueError):
        return None


class NewsEvidence:
    """Each method opens/closes its own connection; safe for concurrent RSS workers.

    The default uses agents.config.state_path and its live/demo separation.
    Explicit paths are intended for isolated tests/research archives.
    """

    def __init__(self, path=None):
        if path is None:
            from .agents.config import state_path
            path = state_path("news_evidence.db")
        self.path = Path(path)

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS revisions (
                revision_id TEXT PRIMARY KEY, story_id TEXT NOT NULL,
                dedup_id TEXT NOT NULL, published_at REAL, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY, revision_id TEXT NOT NULL REFERENCES revisions(revision_id),
                received_at REAL NOT NULL, feed TEXT NOT NULL,
                UNIQUE(revision_id, received_at, feed)
            );
            CREATE INDEX IF NOT EXISTS news_story ON revisions(story_id);
            CREATE INDEX IF NOT EXISTS news_receipt ON observations(received_at);
            CREATE TRIGGER IF NOT EXISTS news_revision_no_update BEFORE UPDATE ON revisions
                BEGIN SELECT RAISE(ABORT, 'immutable news revision'); END;
            CREATE TRIGGER IF NOT EXISTS news_revision_no_delete BEFORE DELETE ON revisions
                BEGIN SELECT RAISE(ABORT, 'immutable news revision'); END;
            CREATE TRIGGER IF NOT EXISTS news_observation_no_update BEFORE UPDATE ON observations
                BEGIN SELECT RAISE(ABORT, 'immutable news observation'); END;
            CREATE TRIGGER IF NOT EXISTS news_observation_no_delete BEFORE DELETE ON observations
                BEGIN SELECT RAISE(ABORT, 'immutable news observation'); END;
        """)
        return db

    def record(self, items: list[dict], *, received_at=None) -> list[dict]:
        """Append actual observations; return items with local evidence metadata.

        Repeat sightings retain first_seen_at. A changed headline/publication date
        under the same source/GUID/link creates an immutable revision. Unknown or
        future publication dates remain archived but are excluded by as_of().
        """
        receipt = _timestamp(time.time() if received_at is None else received_at)
        if receipt is None:
            raise ValueError("received_at must be a positive finite Unix timestamp")
        db = self._connect()
        out = []
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                for item in items:
                    payload = {k: item.get(k) for k in
                               ("title", "source", "link", "guid", "t", "published_raw",
                                "sentiment", "category", "tier")}
                    published = _timestamp(item.get("t"))
                    title = " ".join((item.get("title") or "").lower().split())
                    source = (item.get("source") or "").strip().lower()
                    story = _hash([source, item.get("guid") or item.get("link") or title])
                    revision = _hash([story, payload])
                    dedup = _hash(title)  # grouping only; never discard other outlets' evidence
                    db.execute("INSERT OR IGNORE INTO revisions VALUES (?,?,?,?,?)",
                               (revision, story, dedup, published, json.dumps(payload, sort_keys=True, allow_nan=False)))
                    db.execute("INSERT OR IGNORE INTO observations(revision_id,received_at,feed) VALUES (?,?,?)",
                               (revision, receipt, item.get("feed") or ""))
                    first = db.execute("""SELECT MIN(o.received_at) FROM observations o
                        JOIN revisions r USING(revision_id) WHERE r.story_id=?""", (story,)).fetchone()[0]
                    rev_first = db.execute("SELECT MIN(received_at) FROM observations WHERE revision_id=?",
                                           (revision,)).fetchone()[0]
                    out.append({**item, "story_id": story, "revision_id": revision, "dedup_id": dedup,
                                "published_at": published, "received_at": receipt, "first_seen_at": first,
                                "revision_first_seen_at": rev_first,
                                "first_seen_scope": "local_archive_only",
                                "publication_to_first_seen_seconds": first - published if published else None})
        finally:
            db.close()
        return out

    def as_of(self, cutoff: float, *, max_age_h: float | None = None) -> list[dict]:
        """Last observed revision per story at cutoff (Unix seconds), no lookahead.

        Old headlines first collected today cannot appear in yesterday's history.
        No recency filter by default; callers may supply max_age_h. No assertion
        that first-seen items are new events or were not already priced in.
        """
        if _timestamp(cutoff) is None:
            raise ValueError("cutoff must be a positive finite Unix timestamp")
        if max_age_h is not None and (not math.isfinite(max_age_h) or max_age_h < 0):
            raise ValueError("max_age_h must be nonnegative and finite")
        if not self.path.exists():
            return []
        db = self._connect()
        try:
            rows = db.execute("""SELECT r.*, o.received_at, o.feed,
                MIN(o.received_at) OVER (PARTITION BY r.story_id) AS first_seen_at,
                MIN(o.received_at) OVER (PARTITION BY r.revision_id) AS revision_first_seen_at,
                ROW_NUMBER() OVER (PARTITION BY r.story_id ORDER BY o.received_at DESC, o.id DESC) AS rank
                FROM observations o JOIN revisions r USING(revision_id)
                WHERE o.received_at<=?""", (float(cutoff),)).fetchall()
        finally:
            db.close()
        result = []
        for row in rows:
            pub = row["published_at"]
            if row["rank"] != 1 or pub is None or pub > cutoff:
                continue
            if max_age_h is not None and cutoff - pub > max_age_h * 3600:
                continue
            item = json.loads(row["payload"])
            item.update({k: row[k] for k in ("story_id", "revision_id", "dedup_id", "published_at",
                                           "received_at", "feed", "first_seen_at", "revision_first_seen_at")})
            item["first_seen_scope"] = "local_archive_only"
            item["publication_to_first_seen_seconds"] = row["first_seen_at"] - pub
            result.append(item)
        return sorted(result, key=lambda x: (-x["published_at"], x["story_id"]))

    def report(self, *, include_ablation: bool = False) -> dict:
        """Archive counts/bounds only; does not claim continuous or causal coverage."""
        result = {"observations": 0, "stories": 0, "revisions": 0, "dedup_groups": 0,
                  "first_received_at": None, "last_received_at": None,
                  "unknown_publication_revisions": 0, "sources": [], "feeds": [],
                  "limitations": list(LIMITATIONS), "continuous_coverage_verified": False}
        if self.path.exists():
            db = self._connect()
            try:
                result.update(dict(db.execute("""SELECT COUNT(*) AS observations,
                    MIN(received_at) AS first_received_at, MAX(received_at) AS last_received_at
                    FROM observations""").fetchone()))
                result.update(dict(db.execute("""SELECT COUNT(*) AS revisions,
                    COUNT(DISTINCT story_id) AS stories, COUNT(DISTINCT dedup_id) AS dedup_groups,
                    COALESCE(SUM(published_at IS NULL),0) AS unknown_publication_revisions FROM revisions""").fetchone()))
                result["sources"] = sorted({json.loads(r[0]).get("source") or "unknown"
                                            for r in db.execute("SELECT payload FROM revisions")})
                result["feeds"] = [r[0] for r in db.execute("SELECT DISTINCT feed FROM observations ORDER BY feed")]
            finally:
                db.close()
        if include_ablation:
            result["ablation"] = {
                "point_in_time_replay_available": bool(result["observations"]),
                "paired_evaluation_ready": False, "alpha_established": False,
                "required": ["Forward paired news-on/news-off decisions with identical market inputs and policy versions",
                             "Predeclared horizons, costs, out-of-sample outcomes and uncertainty",
                             "Coverage/gap checks over the evaluation interval and validated entity matching"],
            }
        return result
