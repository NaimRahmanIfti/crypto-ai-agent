"""Point-in-time history is limited to actual local observations, never pubDate."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from engine import news
from engine.news_evidence import NewsEvidence


def item(title="Bitcoin gains", published=100, **extra):
    return {"title": title, "source": "Reuters", "link": "https://example.test/story",
            "guid": "story-1", "t": published, "sentiment": news.score_headline(title),
            "category": "Company / market", "tier": 1, "feed": "test", **extra}


def test_old_headline_is_not_retroactively_available(tmp_path):
    archive = NewsEvidence(tmp_path / "news.db")
    row = archive.record([item()], received_at=1000)[0]
    assert row["published_at"] == 100
    assert row["first_seen_at"] == row["received_at"] == 1000
    assert row["publication_to_first_seen_seconds"] == 900
    assert archive.as_of(999) == []
    assert archive.as_of(1000)[0]["title"] == "Bitcoin gains"
    assert archive.as_of(1000, max_age_h=0.1) == []
    repeated = archive.record([item()], received_at=2000)[0]
    assert repeated["first_seen_at"] == 1000
    assert repeated["received_at"] == 2000
    assert repeated["revision_id"] == row["revision_id"]


def test_revisions_and_reversion_are_point_in_time(tmp_path):
    archive = NewsEvidence(tmp_path / "news.db")
    old = archive.record([item()], received_at=200)[0]
    revised = archive.record([item("Bitcoin falls", published=250)], received_at=300)[0]
    assert old["story_id"] == revised["story_id"]
    assert old["revision_id"] != revised["revision_id"]
    assert revised["first_seen_at"] == 200
    assert revised["revision_first_seen_at"] == 300
    assert archive.as_of(299)[0]["title"] == "Bitcoin gains"
    assert archive.as_of(300)[0]["title"] == "Bitcoin falls"
    archive.record([item()], received_at=400)
    assert archive.as_of(400)[0]["title"] == "Bitcoin gains"
    assert archive.as_of(299)[0]["received_at"] == 200
    report = archive.report(include_ablation=True)
    assert report["revisions"] == 2
    assert report["observations"] == 3
    assert report["ablation"]["alpha_established"] is False
    assert report["ablation"]["paired_evaluation_ready"] is False


def test_future_unknown_and_invalid_revised_publication(tmp_path):
    archive = NewsEvidence(tmp_path / "news.db")
    archive.record([item()], received_at=200)
    archive.record([item(published=0)], received_at=300)
    # Do not silently fall back to the superseded, valid-dated revision.
    assert archive.as_of(300) == []
    archive.record([item(published=500)], received_at=400)
    assert archive.as_of(400) == []
    assert archive.as_of(500)[0]["published_at"] == 500
    assert archive.report()["unknown_publication_revisions"] == 1


def test_dedup_preserves_source_provenance_and_immutable_rows(tmp_path):
    archive = NewsEvidence(tmp_path / "news.db")
    rows = archive.record([item(), item(source="Another outlet")], received_at=200)
    archive.record([item()], received_at=200)
    assert rows[0]["dedup_id"] == rows[1]["dedup_id"]
    assert rows[0]["story_id"] != rows[1]["story_id"]
    assert archive.report()["observations"] == 2
    with sqlite3.connect(archive.path) as db:
        for sql in ("UPDATE revisions SET published_at=1", "DELETE FROM revisions",
                    "UPDATE observations SET received_at=1", "DELETE FROM observations"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(sql)


def test_concurrent_workers_preserve_one_revision(tmp_path):
    archive = NewsEvidence(tmp_path / "news.db")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: archive.record([item()], received_at=200 + n), range(12)))
    report = archive.report()
    assert report["observations"] == 12
    assert report["revisions"] == 1
    assert report["first_received_at"] == 200
    assert report["last_received_at"] == 211


def test_empty_report_does_not_create_archive(tmp_path):
    archive = NewsEvidence(tmp_path / "news.db")
    assert archive.report(include_ablation=True)["ablation"]["point_in_time_replay_available"] is False
    assert archive.as_of(100) == []
    assert not archive.path.exists()


def test_demo_paths_and_cached_live_news_are_isolated(tmp_path, monkeypatch):
    from engine.agents import config
    monkeypatch.setattr(config, "STATE", str(tmp_path))
    monkeypatch.setattr(news._D, "DEMO", False)
    NewsEvidence().record([item()], received_at=200)
    monkeypatch.setattr(news, "_cache", {
        ("BTC", "crypto"): (news.time.time(), {"items": [item()]}),
        ("__feed__", "crypto"): (news.time.time(), {"items": [item()]})})
    monkeypatch.setattr(news._D, "DEMO", True)
    monkeypatch.setattr(news.requests, "get", lambda *a, **kw: pytest.fail("demo fetched network"))
    assert news.headlines("BTC", "crypto")["items"] == []
    assert news.feed("crypto")["items"] == []
    assert news._rss("test", "https://example.test", None) == []
    assert news.evidence_report()["observations"] == 0
    NewsEvidence().record([item("Synthetic headline")], received_at=300)
    assert NewsEvidence().path == tmp_path / "demo" / "news_evidence.db"
    monkeypatch.setattr(news._D, "DEMO", False)
    assert news.evidence_report()["observations"] == 1
    assert NewsEvidence().as_of(400)[0]["title"] == "Bitcoin gains"


def test_network_receipt_is_archived_before_filtering(tmp_path, monkeypatch):
    from engine.agents import config
    monkeypatch.setattr(config, "STATE", str(tmp_path))
    monkeypatch.setattr(news._D, "DEMO", False)
    monkeypatch.setattr(news.time, "time", lambda: 200000)
    class Response:
        content = b'''<rss><channel><title>Reuters</title>
        <item><guid>one</guid><title>Bitcoin gains</title><link>https://example.test/1</link>
        <pubDate>Thu, 01 Jan 1970 00:01:40 GMT</pubDate></item>
        <item><guid>two</guid><title>Undated news</title></item>
        </channel></rss>'''
        def raise_for_status(self):
            pass
    monkeypatch.setattr(news.requests, "get", lambda *a, **kw: Response())
    rows = news._rss("test", "https://example.test/rss", None)
    assert rows[0]["published_at"] == 100
    assert rows[0]["received_at"] == rows[0]["first_seen_at"] == 200000
    assert rows[1]["published_at"] is None
    assert news._merge([rows], 30) == []
    assert news.evidence_report()["observations"] == 2
    assert NewsEvidence().as_of(199999) == []
    assert news._rss("test", "https://example.test/rss", None)[0]["first_seen_at"] == 200000


def test_archive_failure_is_explicit_and_does_not_break_live_api(monkeypatch):
    monkeypatch.setattr(news._D, "DEMO", False)
    class Response:
        content = b'<rss><channel><item><title>Bitcoin gains</title></item></channel></rss>'
        def raise_for_status(self):
            pass
    monkeypatch.setattr(news.requests, "get", lambda *a, **kw: Response())
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")
    monkeypatch.setattr(NewsEvidence, "record", fail)
    rows = news._rss("test", "https://example.test/rss", None)
    assert rows[0]["first_seen_at"] is None
    assert rows[0]["evidence_status"] == "unavailable"


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_reject_invalid_receipt(tmp_path, bad):
    with pytest.raises(ValueError):
        NewsEvidence(tmp_path / "news.db").record([item()], received_at=bad)
