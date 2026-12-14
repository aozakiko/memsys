from memory_system import MemoryStore
from memory_system.course import StudyExtractor


def values(store, at, **opts):
    response = store.query("u", "a", "office", entity="office", now=at,
                           enable_semantic=False, enable_lexical=False, record_access=False,
                           token_budget=8000, **opts)
    return {m["object"] for m in response["memories"]}


def test_scheduled_change_between_notification_and_effective_time(tmp_path):
    with MemoryStore(tmp_path) as s:
        def room(t, value, **kw):
            return s.write("u", "a", value, subject="office", predicate="room", object=value, now=t, **kw)
        original = room(1, "east")
        snap = s.snapshot()
        room(2, "west", valid_from=10, correction=True)
        assert room(3, "east")["id"] == original["id"]
        assert not s.maintain("u", "a", now=4)["archived_ids"]
        assert values(s, 9) == {"east"}
        assert values(s, 10) == {"west"}
        assert values(s, 10, snapshot=snap) == {"east"}
    with MemoryStore(tmp_path) as s:
        assert values(s, 9) == {"east"}
        assert s.maintain("u", "a", now=10)["archived_ids"] == [original["id"]]
        assert values(s, 10, as_of=9, include_archived=True) == {"east"}


def test_graph_cannot_traverse_an_expired_edge_or_another_session(tmp_path):
    with MemoryStore(tmp_path) as s:
        def link(a, b, session="a", **kw):
            return s.write("u", session, a+b, subject=a, predicate="at", object=b, now=1, **kw)["id"]
        mid = link("office", "room", valid_to=5)
        link("room", "building", session="b", shared=True)
        link("room", "hidden", session="b")
        assert values(s, 4) == {"room", "building"}
        assert not values(s, 5)
        s.maintain("u", "a", now=3, max_active=0)
        old = s.snapshot()
        assert not values(s, 4)
        assert values(s, 4, include_archived=True) == {"room", "building"}
        assert values(s, 4, include_archived=True, hops=1) == {"room"}
        s.delete(mid, "u", "a")
        assert not values(s, 4, include_archived=True)
        assert values(s, 4, include_archived=True, snapshot=old) == {"room", "building"}


def test_deadline_question_keeps_original_evidence_and_current_fact(tmp_path):
    with MemoryStore(tmp_path, extractor=StudyExtractor()) as s:
        def say(t):
            s.ingest("u", "a", "我在修编译原理。")
            return s.ingest("u", "a", t)["results"][0]
        first = say("这门课第一次实验截止日是2027-04-08。")
        maybe = say("第一次实验截止日是否从2027年4月8日改到2027年4月9日？")
        assert maybe["action"] == "pending_extraction"
        assert s.snapshot().memories[first["id"]].status == "active"
        notice = "第一次实验截止日从2027年4月8日改到2027年4月9日。"
        confirmed = say(notice)
        assert confirmed["action"] == "updated"
        assert confirmed["memory"]["object"] == "2027-04-09"
        assert confirmed["memory"]["content"] == notice


def test_deadline_replacement_across_clauses_preserves_scope(tmp_path):
    with MemoryStore(tmp_path, extractor=StudyExtractor()) as s:
        def say(t):
            s.ingest("u", "a", "我在修编译原理。")
            return s.ingest("u", "a", t)["results"]

        first = say("第三次实验截止日是2027-05-08。")[0]["id"]
        for text in ("第三次实验没有改到2027-05-12交。",
                     "第三次实验的提交日改到2027-05-12了吗",
                     "第三次实验提交窗口从2027-05-08到2027-05-12。",
                     "第三次实验原定2027-05-08交，第四次实验改到2027-05-12交。"):
            say(text)
            assert s.snapshot().memories[first].status == "active"
        notice = "第三次实验原定于2027年5月8日提交，现推至2027-05-12。"
        change, = say(notice)
        assert change["action"] == "updated"
        assert change["memory"]["content"] == notice
        assert change["memory"]["object"] == "2027-05-12"
        assert change["memory"]["condition"] == "第三次"
        assert first in change["memory"]["replaces"]
