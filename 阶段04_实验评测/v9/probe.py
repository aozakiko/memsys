"""Synthetic deadline, scheduled handoff and two-hop probes. Run from a clean checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

APP = Path(__file__).resolve().parents[2] / "阶段03_系统实现"
sys.path.insert(0, str(APP))
from memory_system import MemoryStore
from memory_system.course import StudyExtractor

# All announcements refer to the first experiment of the course just mentioned.
NOTICES = [
    "第一次实验的提交时间调整到2027-04-19。",
    "这门课第一次实验报告延期至2027-04-19。",
    "第一次实验现改至2027-04-19截止。",
    "第一次实验推迟到2027-04-19交。",
    "第一次实验的交付期限改为2027-04-19。",
    "这门课第一次实验延到2027-04-19交。",
    "第一次实验收件日顺延至2027-04-19。",
    "第一次实验最晚递交时间变更为2027-04-19。",
    "第一次实验报告的新截止日定在2027-04-19。",
    "第一次实验改期，2027-04-19前交齐。",
    "第一次实验的截止日从2027-04-10改到2027-04-19。",
    "第一次实验改为2027年4月19日提交。",
]
OPTIONS = dict(enable_semantic=False, enable_lexical=False, record_access=False, token_budget=8000)


def wording(db, text):
    with MemoryStore(db, extractor=StudyExtractor()) as s:
        def say(t, n):
            return s.ingest("u", "a", t, now=f"2027-04-0{n}T08:00:00+08:00")["results"]
        say("我在修软件测试专题。", 1)
        before = say("这门课第一次实验的提交日期是2027-04-10。", 2)[0]
        assert before["memory"]["object"] == "2027-04-10"
        say("回到软件测试专题的实验安排。", 3)
        try:
            actions = [r["action"] for r in say(text, 4)]
        except ValueError as exc:
            actions = [str(exc)]
        versions = [m for m in s.snapshot().memories.values() if m.predicate == "实验截止日期"]
        old = s.snapshot().memories[before["id"]]
        ok = (len(versions) == 2 and actions == ["updated"] and old.status == "superseded"
              and any(m.object == "2027-04-19" and m.status == "active"
                      and m.valid_from == old.valid_to and old.id in m.replaces for m in versions))
        return dict(notice=text, actions=actions, correct=ok)


def structure(s, seed, **opts):
    r = s.query("u", "a", seed, entity=seed, **OPTIONS, **opts)
    return sorted(item["object"] for item in r["memories"])


def handoff(db):
    result = []
    clock = [10]
    for reopen in (False, True):
        with MemoryStore(db, clock=lambda: clock[0]) as s:
            if not reopen:
                for at, start, obj in [(1, 1, "A"), (2, 20, "B")]:
                    s.write("u", "a", obj, subject="lecture", predicate="room", object=obj,
                            correction=True, valid_from=start, now=at)
            for phase in ("read", "maintenance") if not reopen else ("reopen",):
                if phase == "maintenance":
                    s.maintain("u", "a", enable_time=False, enable_capacity=False, now=10)
                for instant in (19, 20, 21):
                    clock[0] = instant
                    for backend in ("indexed", "scan"):
                        rows = structure(s, "lecture", temporal_backend=backend)
                        result.append(dict(phase=phase, at=instant, backend=backend, rows=rows,
                                           correct=rows == (["A"] if instant < 20 else ["B"])))
    return result


def graph(db):
    cases = []
    with MemoryStore(db) as s:
        for i in range(12):
            seed, room, building = f"course{i}", f"room{i}", f"building{i}"
            def edge(a, b, user="u", session="a", **kw):
                s.write(user, session, a+" "+b, subject=a, predicate="link", object=b,
                        multi_valued=True, now=1, **kw)
            edge(seed, room)
            edge(room, building, session="b", shared=True)
            edge(room, "private", session="b")
            edge(room, "foreign", user="v", shared=True)
            edge(room, "expired", valid_to=5)
            edge(building, "too_far")
        for phase in ("live", "destination_archived", "both_archived"):
            if phase == "destination_archived":
                s.maintain("u", "b", shared=True, max_active=0, now=7)
            if phase == "both_archived":
                s.maintain("u", "a", max_active=0, now=7)
            for i in range(12):
                for hops in (1, 2):
                    rows = structure(s, f"course{i}", hops=hops, include_archived=phase!="live", as_of=8)
                    expected = [f"room{i}"] + ([f"building{i}"] if hops == 2 else [])
                    cases.append(dict(seed=i, phase=phase, hops=hops, rows=rows,
                                      correct=sorted(expected) == rows))
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    dest = p.parse_args().output
    with TemporaryDirectory() as folder:
        root = Path(folder)
        data = dict(wording=[wording(root/str(i), text) for i, text in enumerate(NOTICES)],
                    handoff=handoff(root/"schedule"), graph=graph(root/"graph"))
    totals = {k: [sum(r["correct"] for r in v), len(v)] for k, v in data.items()}
    print(totals)
    files = [Path(__file__), *sorted((APP/"memory_system").glob("*.py"))]
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    with dest.open("x", encoding="utf8") as f:
        json.dump(dict(totals=totals, sha256=hashes, results=data), f, indent=2, ensure_ascii=False)
