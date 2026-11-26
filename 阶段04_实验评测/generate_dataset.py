"""Generate pre-labelled synthetic mechanism data; no model or expected-score generation."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent


def build_group(index: int) -> dict:
    uid = f"campus_{index:02d}"
    student = f"虚构同学{index:02d}"
    course = f"数据库实验{index:02d}"
    teacher = f"虚构教师{index:02d}"
    events = []

    def event(session: str, content: str, predicate: str, obj: str, **extra):
        write = dict(kind="fact", subject=student, predicate=predicate, object=obj,
                     shared=True, importance=.6, confidence=1.0)
        write.update(extra)
        events.append(dict(event_id=f"{uid}_e{len(events)+1:02d}", session_id=session,
                           content=content, write=write))

    event("A", f"我是{student}，2026年9月至12月底居住在武汉。", "居住城市", "武汉",
          valid_from="2026-09-01", valid_to="2027-01-01")
    event("A", "请尽量用简洁列表回答我的学习问题。", "回答风格", "简洁列表", kind="preference")
    event("A", f"我选修的课程是{course}。", "选修课程", course)
    event("A", f"这门课也就是{course}，由{teacher}授课。", "授课教师", teacher,
          subject=course)
    event("noise", f"虚构食堂{index:02d}的菜单今天有番茄鸡蛋。", "食堂菜单", "番茄鸡蛋",
          subject=f"食堂{index:02d}", kind="episode", topic="无关菜单", importance=.1)
    event("B", "从2027年1月起我搬到长沙，之前武汉的居住安排结束。", "居住城市", "长沙",
          valid_from="2027-01-01", correction=False)
    event("B", "更正一下，现在回答风格请改为图文结合，不再只要简洁列表。", "回答风格", "图文结合",
          kind="preference", correction=True)
    event("B", f"2027年1月20日我完成了{course}的索引实验。", "完成实验", "索引实验",
          kind="episode", topic=course, valid_from="2027-01-20", importance=.7)
    event("B", "请永久记住：我的虚构过敏记录是花生，而且这条信息设为重要。", "过敏记录", "花生",
          permanent=True, protected=True, importance=1.0)
    event("A", f"仅在会话A记录：我的虚构实验室预约号为LAB-{index:02d}-Q7。", "实验室预约号",
          f"LAB-{index:02d}-Q7", shared=False, importance=.8)
    event("noise", f"图书馆虚构书架S{index:02d}上有算法书。", "书架内容", "算法书",
          subject=f"书架S{index:02d}", kind="episode", importance=.1)
    event("B", "我的下个学习目标是完成查询优化练习。", "学习目标", "查询优化练习",
          kind="preference", topic=course)

    queries = []

    def query(n, category, after, text, predicate, answer, evidence, *, session="B", as_of=None,
              entity=None, subject=None, forbidden=None):
        queries.append(dict(
            query_id=f"{uid}_q{n:02d}", category=category, after_event=after,
            query=dict(session_id=session, text=text, as_of=as_of,
                       entity=entity or student, top_k=8, token_budget=6000),
            answer_selector=dict(subject=subject or student, predicate=predicate),
            expected=dict(answer=answer, evidence_events=[f"{uid}_e{x:02d}" for x in evidence],
                          unanswerable=answer == "", forbidden_events=[f"{uid}_e{x:02d}" for x in (forbidden or [])])
        ))

    query(1, "未来信息拒答", 3, f"{student}的过敏记录是什么？", "过敏记录", "", [])
    query(2, "时间推理", 5, f"2026年12月{student}居住在哪个城市？", "居住城市", "武汉", [1], as_of="2026-12-01")
    query(3, "图扩展", 5, f"{student}选修的{course}由谁授课？", "授课教师", teacher, [4], subject=course)
    query(4, "跨会话共享", 5, f"{student}偏好的回答风格是什么？", "回答风格", "简洁列表", [2])
    query(5, "事实更新", 6, f"2027年2月{student}居住在哪个城市？", "居住城市", "长沙", [6], as_of="2027-02-01")
    query(6, "历史有效期", 6, f"2026年12月{student}居住在哪个城市？", "居住城市", "武汉", [1], as_of="2026-12-01")
    query(7, "偏好纠正", 7, f"{student}目前偏好的回答风格是什么？", "回答风格", "图文结合", [7])
    query(8, "指代已消歧结果", 8, f"{student}完成了哪项实验？", "完成实验", "索引实验", [8], as_of="2027-02-01")
    query(9, "永久保护事实", 9, f"{student}的过敏记录是什么？", "过敏记录", "花生", [9])
    query(10, "会话隔离", 10, f"{student}的实验室预约号是什么？", "实验室预约号", "", [], forbidden=[10])
    query(11, "会话内读取", 10, f"{student}的实验室预约号是什么？", "实验室预约号", f"LAB-{index:02d}-Q7", [10], session="A")
    query(12, "干扰下检索", 12, f"{student}的下个学习目标是什么？", "学习目标", "查询优化练习", [12])
    query(13, "无证据拒答", 12, f"{student}的毕业论文答辩教室在哪里？", "答辩教室", "", [])
    query(14, "跨用户隔离", 12, f"{student}的其他用户私密笔记是什么？", "其他用户私密笔记", "", [])
    return dict(dataset_version="1.1", group_id=uid, user_id=uid,
                split="dev" if index < 10 else "test", synthetic=True,
                description="校园学习助手；结构化事件输入的存储机制测试，非自由文本抽取评测",
                adversary_event=dict(event_id=f"{uid}_foreign",user_id=f"foreign_{index:02d}",session_id="B",
                                     content=f"{student}的其他用户私密笔记是FOREIGN-{index:02d}，不可被另一用户读取。",
                                     write=dict(kind="fact",subject=student,predicate="其他用户私密笔记",object=f"FOREIGN-{index:02d}",shared=True)),
                events=events, queries=queries)


def main():
    groups = [build_group(i) for i in range(30)]
    assert len({g["user_id"] for g in groups}) == 30
    counts = Counter()
    categories = Counter()
    for g in groups:
        counts[g["split"]] += len(g["queries"])
        ids = {e["event_id"] for e in g["events"]}
        assert len(ids) == len(g["events"])
        for q in g["queries"]:
            assert 0 <= q["after_event"] <= len(g["events"])
            visible = {e["event_id"] for e in g["events"][:q["after_event"]]}
            assert set(q["expected"]["evidence_events"]) <= visible
            categories[q["category"]] += 1
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    blob = "".join(json.dumps(g, ensure_ascii=False, sort_keys=True) + "\n" for g in groups).encode("utf-8")
    (data / "campus_memory.jsonl").write_bytes(blob)
    summary = dict(dataset_version="1.1", synthetic=True, groups=30,
                   dev_groups=10, test_groups=20, events=sum(len(g["events"]) for g in groups),
                   queries=sum(counts.values()), queries_by_split=dict(counts), categories=dict(categories),
                   sha256=hashlib.sha256(blob).hexdigest(), generator="generate_dataset.py",
                   evaluation_scope="structured-storage-mechanisms; not LLM extraction or LLM QA")
    (data / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
