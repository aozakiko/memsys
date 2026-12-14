"""One further synthetic set for the frozen course_deadlines_v3 rules."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from probe import wording, APP
import hashlib

NEW = [
    "老师说第一次实验报告的截止日期推迟到2027年4月19日。",
    "第一次实验的交付时间现调整为2027-04-19。",
    "第一次实验原定2027-04-10交，现在推至2027-04-19。",
    "第一次实验的最迟交卷日由2027-04-10变成2027-04-19。",
    "第一次实验本次延长至2027-04-19收件。",
    "第一次实验的提交期限从2027年4月10日顺延至2027年4月19日。",
    "第一次实验的提交日更正为2027年04月19日。",
    "第一次实验的报告改在2027-04-19之前交。",
    "第一次实验顺延九天，新的截止日是2027-04-19。",
    "第一次实验延期至2027年4月19日收。",
    "助教通知第一次实验的最后上交时间改到2027-04-19。",
    "第一次实验请以2027-04-19为新的提交期限。",
]

if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        rows = [wording(Path(folder)/str(i), t) for i,t in enumerate(NEW)]
    sha = {f.name:hashlib.sha256(f.read_bytes()).hexdigest()
           for f in [Path(__file__), Path(__file__).with_name("probe.py"),
                     APP/"memory_system"/"course.py", APP/"memory_system"/"store.py"]}
    result = dict(sha256=sha, results=rows, correct=sum(row["correct"] for row in rows))
    print(result["correct"], [i+1 for i,row in enumerate(rows) if not row["correct"]])
    with Path(sys.argv[1]).open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
