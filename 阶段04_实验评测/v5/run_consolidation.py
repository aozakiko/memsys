"""Replay campus episodes under four consolidation strategies."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "阶段03_系统实现"))
from memory_system import MemoryStore


NOW = "2026-12-14"
START = "2026-12-01"
USER, SESSION = "student", "study"
PROFILES = ("retain", "archive", "legacy_excerpt", "validated_excerpt")


def campus_group(i):
    topic = f"实验 LAB{i:02d}"
    key = f"A{i+301}"
    facts = (f"截止为12月{i+15}日", f"在{key}提交", "暂不接收邮件")
    shared = f"{topic}复习完成。"
    episodes = [shared] + [f"{shared}{fact}。" for fact in facts]
    return topic, episodes, facts


def storage(store):
    result = store.stats()
    return {"active": result["active"], "bytes": result["bytes_by_type"]}


def run(profile, directory, group_count):
    rows, queries = [], []
    with MemoryStore(directory, checkpoint_every=0) as store:
        for i in range(group_count):
            topic, episodes, facts = campus_group(i)
            ids = [
                store.write(USER, SESSION, text, kind="episode", topic=topic, object=topic, valid_from=START,
                            now=START, deduplicate=False)["id"]
                for text in episodes
            ]
            if profile == "archive":
                store.maintain(USER, SESSION, max_active=0, now=NOW, enable_time=False, enable_conflict=False)
            elif profile == "legacy_excerpt":
                # Replay the previous first-sentence policy through the same engine.
                text = episodes[0].split("。", 1)[0]
                archive = store.maintain(USER, SESSION, max_active=i, now=NOW, enable_time=False, enable_conflict=False)
                assert set(archive["archived_ids"]) == set(ids)
                store.write(USER, SESSION, text, kind="summary", subject=USER, predicate="主题摘要", object=topic,
                            topic=topic, valid_from=START, now=NOW,
                            importance=1.0, deduplicate=False, resolve_conflicts=False)
            elif profile == "validated_excerpt":
                result = store.maintain(USER, SESSION, topic=topic, consolidate=True, now=NOW,
                                        enable_capacity=False, enable_time=False, enable_conflict=False)
                assert len(result["summaries"]) == 1 and set(result["archived_ids"]) == set(ids)
            before = storage(store)
            store.checkpoint()
            rows.append({"turns":4*(i+1), "before_checkpoint":before, "after_checkpoint":storage(store)})
        for i in range(group_count):
            topic, _, facts = campus_group(i)
            package = store.query(USER, SESSION, f"{topic}去哪提交、何时截止、接收邮件吗？", as_of=NOW,
                                  now=NOW, top_k=6, token_budget=6000, record_access=False)
            evidence = "\n".join(row["content"] for row in package["memories"] if row["object"] == topic)
            hits = [fact in evidence for fact in facts]
            queries.append({"topic":topic,"expected":facts,"hits":hits,"retrieved":package["memories"],
                            "latency_ms":package["latency_ms"]})
        last_seq = store.snapshot(include_archived=False).seq
    with MemoryStore(directory) as reopened:
        assert reopened.snapshot(include_archived=False).seq == last_seq
        if profile != "retain":
            archived = next(row for row in reopened.list_memories(USER, SESSION) if row["status"] == "archived")
            topic = archived["topic"]
            i = int(topic.rsplit("LAB",1)[1])
            assert reopened.restore(archived["id"], USER, SESSION)["memory"]["content"] in campus_group(i)[1]
    final = rows[-1]["after_checkpoint"]["bytes"]["total"]
    return {"groups":group_count,"complete_evidence":sum(all(row["hits"]) for row in queries),
            "fact_hits":sum(sum(row["hits"]) for row in queries),
            "mean_query_ms":mean(row["latency_ms"] for row in queries),
            "persisted_bytes_per_turn":final/(4*group_count),"storage":rows,"queries":queries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=12, choices=range(1, 13), metavar="1..12")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="campus-consolidation-") as directory:
        profiles = {name:run(name, Path(directory)/name, args.groups) for name in PROFILES}
    project = Path(__file__).resolve().parents[2]
    source_files = [Path(__file__), *(project / "阶段03_系统实现/memory_system").glob("*.py")]
    sources = {p.relative_to(project).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(source_files)}
    data = {"date":NOW,"embedding":"hash","budget_unit":"utf8_bytes","source_sha256":sources,"profiles":profiles}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
    for name, result in profiles.items():
        print(name, result["complete_evidence"], result["fact_hits"], result["persisted_bytes_per_turn"])


if __name__ == "__main__":
    main()
