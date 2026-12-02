import json
import zlib

import pytest

from memory_system import MemoryStore
from memory_system.store import canonical, envelope


NOW = "2026-11-26T18:00:00+00:00"


class FixedExtractor:
    name = "v3-test-extractor"

    def __init__(self, candidates):
        self.candidates = candidates

    def extract(self, text, user_id, now, context=None):
        return iter(self.candidates)


def test_occurrence_time_is_independent_of_validity_and_knowledge_time(tmp_path):
    with MemoryStore(tmp_path) as store:
        out = store.ingest("u", "s", "昨天完成课程汇报", now=NOW)
        episode = out["results"][0]["memory"]
        # At the UTC anchor, the local calendar has already reached November 27.
        occurs = "2026-11-25T16:00:00+00:00"
        assert episode["event_time"] == occurs
        assert episode["valid_from"] == episode["created_at"] == NOW
        out = store.query("u", "s", "课程汇报", as_of=occurs, record_access=False)
        assert out["memories"] == []
        out = store.query("u", "s", "课程汇报", as_of=NOW, record_access=False)
        assert out["memories"][0]["event_time"] == occurs
        assert store.timeline("u", "s", episode["id"])[0]["at"] == NOW
        assert store.timeline("u", "s", episode["id"])[0]["event_time"] == occurs

        scheduled = store.ingest("u", "s", "我明天住在上海", now=NOW)["results"][0]["memory"]
        assert scheduled["valid_from"] == "2026-11-27T16:00:00+00:00"
        assert scheduled["event_time"] is None
        for text in ("完成复习", "昨天准备今天提交", "2026-11-26至2026年11月27日复习"):
            episode = store.ingest("u", "s", text, now=NOW)["results"][0]["memory"]
            assert episode["event_time"] is None
        episode = store.ingest("u", "s", "2026年11月10日参加答疑", now=NOW)["results"][0]["memory"]
        assert episode["event_time"] == "2026-11-09T16:00:00+00:00"


def test_same_episode_on_distinct_days_is_not_a_duplicate(tmp_path):
    with MemoryStore(tmp_path) as store:
        def put(event_time):
            return store.write("u", "s", "course review", kind="episode", event_time=event_time, now=NOW)

        first = put("2026-11-20T18:00:00+08:00")
        second = put("2026-11-21T18:00:00+08:00")
        unknown = put(None)
        duplicate = put("2026-11-20T10:00:00Z")
        assert len({first["id"], second["id"], unknown["id"]}) == 3
        assert duplicate["id"] == first["id"] and duplicate["action"] == "duplicate"

        store.maintain("u", "s", max_active=0, now=NOW)
        assert store.list_memories("u", "s")[0]["event_time"] == "2026-11-20T10:00:00+00:00"
    with MemoryStore(tmp_path) as store:
        out = store.query("u", "s", "course review", include_archived=True, as_of=NOW,
                          token_budget=6000, record_access=False)
        events = {m["id"]: m["event_time"] for m in out["memories"]}
        assert events[first["id"]] == "2026-11-20T10:00:00+00:00"
        assert events[unknown["id"]] is None
        result = store.restore(first["id"], "u", "s", now=NOW)
        assert result["memory"]["event_time"] == events[first["id"]]


@pytest.mark.parametrize("correction", [False, True])
def test_disjoint_facts_touching_epoch_do_not_conflict(tmp_path, correction):
    with MemoryStore(tmp_path) as store:
        old = store.write("u", "s", "East campus", predicate="campus", object="East",
                          valid_from=-10, valid_to=0, now=-10)
        new = store.write("u", "s", "West campus", predicate="campus", object="West",
                          valid_from=0, now=1, correction=correction)
        assert new["action"] == "inserted"
        assert new["memory"]["replaces"] == ()
        assert store.snapshot().memories[old["id"]].status == "active"

        for instant, expected in ((-1, old["id"]), (0, new["id"])):
            result = store.query("u", "s", "campus", as_of=instant, now=1,
                                 token_budget=4000, record_access=False)
            assert [row["id"] for row in result["memories"]] == [expected]


def test_legacy_checkpoint_and_compressed_archive_leave_time_unknown(tmp_path):
    with MemoryStore(tmp_path) as store:
        mid = store.write("u", "s", "legacy review", kind="episode", valid_from="2026-11-01", now=NOW)["id"]
        store.maintain("u", "s", max_active=0, now=NOW)
    checkpoint = tmp_path / "checkpoint.json"
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))["payload"]
    stub = payload["memories"][0]
    del stub["event_time"]
    checkpoint.write_bytes(canonical(envelope(payload)))
    archive = tmp_path / "archive" / stub["archive_ref"]
    original = json.loads(zlib.decompress(archive.read_bytes()))["payload"]
    del original["event_time"]
    archive.write_bytes(zlib.compress(canonical(envelope(original))))
    with MemoryStore(tmp_path) as store:
        result = store.restore(mid, "u", "s", now=NOW)["memory"]
        assert result["event_time"] is None
        assert result["valid_from"] == "2026-11-01T00:00:00+00:00"
        assert result["created_at"] == NOW


def test_ingest_publishes_one_version_for_within_turn_duplicate_and_correction(tmp_path):
    candidates = [
        dict(content="initial campus", predicate="campus", object="East", valid_from="2026-11-18"),
        dict(content="same campus", predicate="campus", object="East", valid_from="2026-11-18"),
        dict(content="corrected campus", predicate="campus", object="West", valid_from="2026-11-22", correction=True),
    ]
    with MemoryStore(tmp_path, extractor=FixedExtractor(candidates), checkpoint_every=0) as store:
        original = store.snapshot()
        out = store.ingest("u", "s", "single turn", now=NOW)
        first, duplicate, corrected = out["results"]
        seq = out["seq"]
        assert seq == original.seq + 1
        assert {row["seq"] for row in out["results"]} == {seq}
        assert [row["action"] for row in out["results"]] == ["inserted", "duplicate", "updated"]
        assert first["id"] == duplicate["id"]
        assert first["memory"] == duplicate["memory"]
        assert first["memory"]["status"] == "superseded"
        assert first["memory"]["access_count"] == 1
        assert corrected["memory"]["replaces"] == (first["id"],)
        assert original.memories == {}
        assert store.snapshot().index_version == original.index_version + 1
        rows = (tmp_path / "wal.jsonl").read_bytes().splitlines()
        assert len(rows) == 1
        history = json.loads(rows[0])["payload"]
        assert {m["id"] for m in history["changes"]} == {first["id"], corrected["id"]}
        assert len(history["changes"]) == 2
        assert [e["event"] for e in history["events"]] == [
            "inserted", "confirmed_duplicate", "superseded", "updated"
        ]
    with MemoryStore(tmp_path) as reopened:
        assert reopened.stats()["seq"] == seq
        assert reopened.snapshot().memories[corrected["id"]].status == "active"


@pytest.mark.parametrize("error_kind", ["invalid_candidate", "extractor_failure"])
def test_rejected_ingest_leaves_storage_and_working_memory_unchanged(tmp_path, error_kind):
    class LateFailureExtractor:
        name = "late-failure-test"

        def extract(self, text, user_id, now, context=None):
            yield dict(content="would invalidate an older fact", predicate="campus", object="West", correction=True)
            if error_kind == "extractor_failure":
                raise ValueError("extractor stopped")
            yield dict(content="has malformed time", kind="episode", event_time="unknown date")

    with MemoryStore(tmp_path, extractor=LateFailureExtractor(), checkpoint_every=0) as store:
        old = store.write("u", "s", "old campus", predicate="campus", object="East", now=NOW)
        before = store.snapshot()
        wal = (tmp_path / "wal.jsonl").read_bytes()
        assert store.stats()["working_memory_sessions"] == 1
        with pytest.raises(ValueError):
            store.ingest("u", "s", "one failed turn", now=NOW)
        assert store.snapshot() == before
        assert (tmp_path / "wal.jsonl").read_bytes() == wal
        assert store.snapshot().memories[old["id"]].status == "active"
        store.extractor = FixedExtractor([])
        assert store.ingest("u", "fresh", "no candidate", now=NOW) == {
            "extractor": FixedExtractor.name, "seq": before.seq, "results": []
        }
        assert store.stats()["working_memory_sessions"] == 1
