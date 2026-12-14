"""Check actual store boundaries on the V6 campus development split."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from freeze import lines, sha, dump

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "阶段03_系统实现"))
from memory_system import MemoryStore


def run(folder):
    meta = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    source = folder/"campus/input.jsonl"
    if sha(source) != meta["files"]["campus/input.jsonl"]:
        raise ValueError("Changed input")
    for g in lines(source):
        if g["split"] != "dev":
            continue
        with TemporaryDirectory() as work, MemoryStore(work) as store:
            ids, pos = defaultdict(set), 0
            for q in g["questions"]:
                if q["after"] < pos:
                    raise ValueError("Replay moved backwards")
                while pos < q["after"]:
                    e = g["events"][pos]
                    obj = store.ingest(g["user"], e["session"], e["text"], now=e["at"])
                    for record in obj["results"]:
                        ids[record["id"]].add(e["id"])
                    pos += 1
                now = g["events"][pos-1]["at"]
                result = store.query(g["user"], q["session"], q["text"], as_of=now, now=now,
                                     token_budget=6000, top_k=6, record_access=False)
                selected = {event for row in result["memories"] for event in ids[row["id"]]}
                visible = {e["id"] for e in g["events"][:pos] if e["session"] == q["session"]}
                if not selected <= visible or result["used_tokens"] > 6000:
                    raise ValueError("Visibility or budget violation")
                yield dict(id=q["id"], selected=sorted(selected), after=pos, seq=result["snapshot_seq"],
                           bytes=result["used_tokens"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(run(args.folder))
    path = args.folder/"campus/labels.private.jsonl"
    meta = json.loads((args.folder/"manifest.json").read_text(encoding="utf8"))
    if sha(path) != meta["files"]["campus/labels.private.jsonl"]:
        raise ValueError("Changed labels")
    count = meta["datasets"]["campus"]["counts"]["dev_questions"]
    if len(rows) != count:
        raise ValueError("Missing development queries")
    scores = Counter()
    with path.open(encoding="utf8") as gold, args.output.open("x", encoding="utf8") as out:
        for row in rows:
            label = json.loads(next(gold))
            if label["id"] != row["id"]:
                raise ValueError("Expected development labels first")
            required = set(label["evidence"])
            returned = set(row["selected"])
            row["complete"] = required <= returned if required else None
            row["excluded_hits"] = sorted(returned.intersection(label["forbidden"]))
            scores["queries"] += 1
            scores["answerable"] += bool(required)
            scores["complete"] += bool(row["complete"])
            scores["excluded_hits"] += bool(row["excluded_hits"])
            dump(out, row)
    print(dict(scores))
