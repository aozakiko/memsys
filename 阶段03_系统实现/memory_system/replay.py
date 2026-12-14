"""Capture an isolated course history through the same public API as the assistant."""
from pathlib import Path
from tempfile import TemporaryDirectory

from .course import StudyExtractor
from .store import MemoryStore

USER = "campus-student"
SESSION = "database-lab"
COURSE = "数据库原理"
QUESTION = "数据库原理的实验截止日期是哪天？"
HISTORY = "2027-03-01T23:59:59+08:00"
STEPS = [
    ("写入通知", "2027-03-01T09:00:00+08:00"),
    ("访问记忆", "2027-03-01T16:30:00+08:00"),
    ("更新截止日期", "2027-03-02T10:00:00+08:00"),
    ("回看历史", "2027-03-03T14:00:00+08:00"),
    ("归档旧版本", "2027-03-04T09:30:00+08:00"),
    ("恢复历史版本", "2027-03-05T11:00:00+08:00"),
]


def _read(store, at, *, historical=False, archive=False, access=False):
    result = store.query(USER, SESSION, QUESTION, now=at, as_of=HISTORY if historical else at,
                         record_access=access, include_archived=archive, top_k=6, token_budget=6000,
                         entity=COURSE)
    facts = [m for m in result["memories"] if m["subject"] == COURSE
             and m["predicate"] == "实验截止日期"]
    if len(facts) > 1 or (not facts and not historical):
        raise RuntimeError("请核对当前读取时点的截止日期版本")
    return dict(fact=facts[0] if facts else None, snapshot=result["snapshot_seq"],
                used=result["used_tokens"], budget=result["token_budget"],
                candidates=result["candidate_count"], archive=archive,
                as_of=HISTORY if historical else at)


def _frame(store, step, action):
    label, at = STEPS[step]
    # All probes after the demonstrated action are read-only.
    versions = [{key: row[key] for key in ("id", "object", "status", "version", "valid_from",
                "valid_to", "access_count", "replaces", "session_id", "archived_status")}
                for row in store.list_memories(USER, SESSION) if row["predicate"] == "实验截止日期"]
    versions.sort(key=lambda r: r["version"])
    ids = {v["id"] for v in versions}
    events = [e for e in store.timeline(USER, SESSION) if e["memory_id"] in ids]
    return dict(label=label, at=at, versions=versions, events=events, action=action,
                current=_read(store, at), history=_read(store, at, historical=True) if step >= 2 else None,
                expanded=_read(store, at, historical=True, archive=True) if step == 4 else None)


def capture():
    frames = []
    with TemporaryDirectory(prefix="memsys-course-") as tmp:
        with MemoryStore(Path(tmp), extractor=StudyExtractor()) as store:
            for i, (_, at) in enumerate(STEPS):
                if i in (0, 2):
                    intro, text = (("我选了数据库原理。", "这门课的实验原定2027-03-08交。") if i == 0 else
                                   ("回到数据库原理的实验安排。", "老师通知，这次实验延期到2027-03-12。"))
                    store.ingest(USER, SESSION, intro, now=at)
                    result = store.ingest(USER, SESSION, text, now=at)["results"][0]
                    action = dict(text=text, intro=intro, id=result["id"], operation=result["action"])
                    if i == 0:
                        original = result["id"]
                elif i in (1, 3):
                    action = _read(store, at, historical=i == 3, access=True)
                elif i == 4:
                    action = store.maintain(USER, SESSION, now=at, enable_time=False, enable_capacity=False)
                else:
                    result = store.restore(original, USER, SESSION, now=at)
                    action = dict(id=original, status=result["memory"]["status"])
                frames.append(_frame(store, i, action))
        with MemoryStore(tmp) as reopened:
            restored = _frame(reopened, 5, action)
            if restored != frames[-1]:
                raise RuntimeError("重启后版本、检索或事件不一致")
            seq = reopened.stats()["seq"]
    return dict(frames=frames, session=SESSION, question=QUESTION, subject=COURSE, verified_seq=seq)
