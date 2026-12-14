"""Controlled ranking probe: vary one coefficient while keeping other ratios fixed."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from index_bench import save, save_rows, sha, source_hashes
from run_retrieval_v4 import trial_uuids
from memory_system import MemoryStore

BASE = (.55, .20, .15, .10)
FACTORS = ("relevance", "importance", "recency", "access")
DAY = 86400


def probe(group):
    with TemporaryDirectory() as tmp, patch("memory_system.store.uuid", trial_uuids()), MemoryStore(tmp) as store:
        names = {}
        fixtures = [("数据库", 50, .45), ("操作系统", 50, 1.), ("编译原理", 1, .45), ("软件工程", 50, .45)]
        for i in (0, 1, 3, 2):
            course, age, importance = fixtures[i]
            text = f"{course}实验班{group}验收地点为B{301+i}。"
            if i == 3:
                hot_text = text
            item = store.write("u", "s", text, subject=course, predicate="教室",
                               now=(100-age)*DAY, importance=importance)
            names[item["id"]] = FACTORS[i]
        for j in range(3):
            hit = store.query("u", "s", hot_text, top_k=1, weights=(1,0,0,0),
                              now=99*DAY+j, as_of=99*DAY+j, token_budget=2000)
            if names[hit["memories"][0]["id"]] != "access":
                raise ValueError("Access probe missed")
        for i, factor in enumerate(FACTORS):
            for value in (0, .1, .2, .4, .6, .8, 1):
                weights = [value if k == i else w*(1-value)/(1-BASE[i]) for k,w in enumerate(BASE)]
                r = store.query("u", "s", f"数据库实验班{group}验收地点", top_k=4,
                                weights=weights, now=100*DAY, as_of=100*DAY, record_access=False,
                                enable_mmr=False, token_budget=6000)
                ranked = [names[item["id"]] for item in r["memories"]]
                if len(ranked) != 4:
                    raise ValueError("Missing rank candidate")
                yield dict(group=group, factor=factor, value=value, weights=weights, ranked=ranked,
                           components=[item["score_components"] for item in r["memories"]])


def main(out):
    out.mkdir(parents=True)
    rows = [r for group in range(12) for r in probe(group)]
    save_rows(out / "probe.jsonl", rows)
    summary = {}
    for r in rows:
        key = f"{r['factor']}={r['value']}"
        summary.setdefault(key, Counter())[r["ranked"][0]] += 1
    save(out / "summary.json", dict(script=sha(Path(__file__)), source=source_hashes(), wins=summary))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
