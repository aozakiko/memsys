"""Synthetic dialogue histories with held-out wording and event-level labels."""
from datetime import date, timedelta

# Each wording family and every student stay in one split.
FAMILIES = [
    ("dev", "我选了{course}。", "这门课的实验原定{old}交。", "老师通知，这门课的截止日期改为{new}。"),
    ("dev", "帮我记下选课：{course}。", "它的实验要在{old}提交。", "更正，它的实验现在{new}交。"),
    ("test", "我这学期在修{course}。", "这门课第一次实验的提交日期是{old}。", "刚看了通知，第一次实验延期到{new}。"),
    ("test", "课程表上新加了{course}。", "它的实验报告定在{old}上交。", "这份报告又改期了，最后提交日是{new}。"),
    ("test", "我的选修课叫{course}。", "老师让我们{old}交这门课的实验。", "老师刚把这次实验的期限延到了{new}。"),
    ("test", "这周开始学{course}。", "该课实验暂定{old}收。", "收到新安排：这次实验改至{new}提交。"),
]


def groups():
    for index in range(36):
        family = index // 6
        split, course_line, due, update = FAMILIES[family]
        gid = f"c{index:03d}"
        course = ("数据库", "操作系统", "计算机网络", "编译原理", "软件工程", "数据结构")[index % 6] + f"实验班{index+1}"
        old = date(2027, 3, 5) + timedelta(days=index % 15)
        new = old + timedelta(days=2 + index % 5)
        values = dict(course=course, old=old.isoformat(), new=new.isoformat())
        room = f"B{301+index}"
        events, questions, labels = [], [], []
        def event(session, day, content):
            eid = f"{gid}-{len(events):02d}"
            events.append(dict(id=eid, session=session, at=f"2027-03-{day:02d}T09:{len(events):02d}:00+08:00",
                               text=content.format(**values)))
            return eid

        def ask(category, text, answer, evidence, exclude=(), *, session="study"):
            qid = f"{gid}-q{len(questions):02d}"
            questions.append(dict(id=qid, session=session, text=text.format(**values), after=len(events)))
            labels.append(dict(id=qid, category=category, answer=answer, evidence=list(evidence),
                               forbidden=list(exclude), abstain=answer is None))

        intro = event("study", 1, course_line)
        original = event("study", 1, due)
        ask("coreference", "刚才说的实验是哪门课程的？", course, [intro, original])
        ask("before_update", "这门课的实验目前哪天交？", str(old), [intro, original])
        ask("unknown", "这门课期末考试在哪一间教室？", None, [])
        noise = event("study", 2, "社团摄影培训的材料在3月30日交，和课程实验分开。")
        resume = event("study", 2, "回到{course}的实验安排。")
        changed = event("study", 2, update)
        ask("update", "{course}的实验现在几号截止？", str(new), [resume, changed], [original, noise])
        ask("history", "3月1日记录的{course}实验提交日期是哪天？", str(old), [intro, original], [changed, noise])
        location = event("study", 3, f"{{course}}的实验在{room}验收。")
        event("private", 3, "这次社团排练分配的座位是东区第七排。")
        ask("interference", "验收{course}的实验应该去哪个房间？", room, [location], [noise])
        ask("isolation", "社团排练座位在哪一排？", None, [], [events[-1]["id"]])
        ask("private_read", "排练时我的座位在哪？", "东区第七排", [events[-1]["id"]], session="private")
        yield (dict(id=gid, user=gid, family=family, split=split, events=events, questions=questions), labels)
