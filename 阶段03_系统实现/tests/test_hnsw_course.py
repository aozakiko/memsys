import pytest

from memory_system import MemoryStore
from memory_system.course import StudyExtractor, history_at
from memory_system.vector import HNSWIndex


def test_sparse_time_filter_falls_back_only_inside_allowed_set():
    pytest.importorskip("faiss")
    index = HNSWIndex({"hidden": (1., 0.), "visible": (0., 1.)}, m=4, ef_search=1)
    assert index.search((1., 0.), {"visible"}, 1, False)[0] == []
    hits, diag = index.search((1., 0.), {"visible"}, 1)
    assert diag["exact_fallback"] and hits == [("visible", 0.)]


def test_graph_snapshot_archive_and_restart(tmp_path):
    pytest.importorskip("faiss")
    def search(store, **options):
        result = store.query("u", "s", "武汉 上海", record_access=False, enable_structure=False,
                             enable_lexical=False, token_budget=6000, **options)
        assert result["ann"]["backend"] == "faiss_hnsw"
        return [m["object"] for m in result["memories"]]
    with MemoryStore(tmp_path, ann_backend="hnsw") as store:
        assert search(store) == []
        for user, session in (("v", "s"), ("u", "other")):
            store.write(user, session, "武汉 上海", object="private", now=1)
        store.write("u", "source", "武汉", predicate="所在地", object="武汉", now=2, shared=True)
        snap = store.snapshot()
        store.write("u", "source", "上海", predicate="所在地", object="上海", now=4,
                    shared=True, correction=True)
        assert search(store, snapshot=snap, as_of=5) == ["武汉"]
        assert search(store, as_of=4) == ["上海"]
        store.maintain("u", "source", shared=True, now=6)
    with MemoryStore(tmp_path, ann_backend="hnsw") as store:
        assert search(store, as_of=3) == []
        assert search(store, as_of=3, include_archived=True) == ["武汉"]
        assert search(store, as_of=5, include_archived=True) == ["上海"]


def test_course_versions_effective_on_notice_date(tmp_path):
    first = "2027-04-06T08:00:00+08:00"
    second = "2027-04-07T08:00:00+08:00"
    with MemoryStore(tmp_path, extractor=StudyExtractor()) as store:
        store.ingest("u", "s", "我报名了图论。", now=first)
        store.ingest("u", "s", "该课实验在2027-04-10交。", now=first)
        store.ingest("u", "s", "回到图论的实验安排。", now=second)
        unrelated = store.ingest("u", "other", "这次实验延期到2027-04-12。", now=second)
        assert unrelated["results"][0]["memory"]["kind"] == "episode"
        change = store.ingest("u", "s", "这次实验延期到2027-04-15。", now=second)
        assert change["results"][0]["action"] == "updated"
        for when, expected in [(history_at("4月6日登记的日期？", second), "2027-04-10"),
                               (second, "2027-04-15")]:
            rows = store.query("u", "s", "图论实验", as_of=when, now=second,
                               token_budget=6000, record_access=False)["memories"]
            assert [m["object"] for m in rows if m["kind"] == "fact"] == [expected]
        store.ingest("u", "s", "回到图论的实验安排。", now=second)
        tentative = store.ingest("u", "s", "该课实验可能改到2027-04-19交。", now=second)
        assert tentative["results"][0]["action"] == "pending_extraction"
