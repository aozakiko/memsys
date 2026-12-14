"""Replay confirmed changes and controls against the same active deadline."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v9"))
from probe import wording, NOTICES, MemoryStore, StudyExtractor, APP
from fresh import NEW

CASES = [
    "第一次实验原定于2027年4月10日提交，现调整至2027年4月19日。",
    "第一次实验的提交日期由2027-04-10推迟到2027年4月19日。",
    "第一次实验的交卷日从2027-04-10变更为2027-04-19。",
    "第一次实验报告改在2027年4月19日交齐。",
    "第一次实验收件时间延长到2027年4月19日。",
    "这门课第一次实验以2027年4月19日为新截止日。",
]
CONTROLS = [
    "第一次实验没有改到2027-04-19交。",
    "第一次实验的提交日改到2027-04-19了吗",
    "第一次实验的截止日期可能从2027-04-10改到2027-04-19。",
    "第一次实验的提交日期暂定改到2027-04-19，待确认。",
    "第一次实验的提交窗口从2027-04-10到2027-04-19。",
    "第一次实验原定2027-04-10交，第二次实验改到2027-04-19交。",
    "第一次实验的截止日改到2027-02-29。",
    "第一次实验取消了2027-04-19的提交安排。",
]


def control(db, text):
    with MemoryStore(db, extractor=StudyExtractor()) as s:
        for i, t in enumerate(["我在修软件测试专题。", "第一次实验提交日期是2027-04-10。",
                               "回到软件测试专题的实验安排。", text], 1):
            try:
                actions = s.ingest("u", "a", t, now=f"2027-04-0{i}T08:00:00+08:00")["results"]
            except ValueError as exc:
                return dict(notice=text, error=str(exc), correct=False)
            if i == 2:
                mid = actions[0]["id"]
        active = [m for m in s.snapshot().memories.values() if m.predicate == "实验截止日期"
                  and m.condition == "第一次" and m.status == "active"]
        return dict(notice=text, actions=[r["action"] for r in actions],
                    correct=len(active) == 1 and active[0].id == mid and active[0].object == "2027-04-10")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        runs = {name: [fn(Path(tmp)/name/str(i), t) for i,t in enumerate(cases)]
                for name,cases,fn in [("original", NOTICES, wording), ("previous", NEW, wording),
                                      ("changes", CASES, wording), ("controls", CONTROLS, control)]}
    totals = {k:[sum(r["correct"] for r in v),len(v)] for k,v in runs.items()}
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
              [Path(__file__), APP/"memory_system/course.py", APP/"memory_system/store.py"]}
    print(totals)
    with Path(sys.argv[1]).open("x", encoding="utf8") as f:
        json.dump(dict(sha=hashes, totals=totals, results=runs), f, ensure_ascii=False, indent=2)
