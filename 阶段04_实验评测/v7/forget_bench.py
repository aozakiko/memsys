"""Replay matched facts with different hot/cold histories and archive policies."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from statistics import mean

from index_bench import save, save_rows, sha, source_hashes
from run_retrieval_v4 import trial_uuids
from memory_system import MemoryStore

POLICIES = {"none": (False, False, False, 2), "time": (True, False, False, 2),
            "capacity_k1": (False, True, False, 1), "capacity_k2": (False, True, False, 2),
            "conflict": (False, False, True, 2), "combined": (True, True, True, 2)}
DAY = 86400
START = 1800000000


def run(group, policy):
    decay, capacity, conflict, k = POLICIES[policy]
    user, session = f"s{group}", "study"
    with (TemporaryDirectory() as tmp, patch("memory_system.store.uuid", trial_uuids()),
          MemoryStore(tmp) as store):
        ids, texts = {}, {}
        def write(i, day, changed=False):
            code = f"CS{group:02d}{i:02d}"
            room = f"{'B' if changed else 'A'}{300+i}"
            name = f"{i}-new" if changed else str(i)
            text = f"{code} 的上课教室是 {room}"
            r = store.write(user, session, text, subject=code, predicate="教室", object=room,
                            now=START+day*DAY, protected=i == 0, correction=changed)
            ids[name], texts[name] = r["id"], text
            if changed and r["action"] != "updated":
                raise ValueError("Expected replacement")
        for i in range(12):
            write(i, i)
        for i in range(12, 16):
            write(i, 45)
        for i in (1, 2):
            write(i, 46, True)
        for day, i in [(47, 3), (48, 4), (50, 3), (51, 4), (57, 5), (58, 6), (59, 7)]:
            now = START + day*DAY
            r = store.query(user, session, texts[str(i)], as_of=now, now=now, top_k=1,
                            weights=(1,0,0,0), token_budget=2000)
            if r["memories"][0]["id"] != ids[str(i)]:
                raise ValueError("Access did not reach target")
        store.checkpoint()
        before = store.stats()["bytes_by_type"]
        now = START + 60*DAY
        store.maintain(user, session, max_active=5, half_life_days=30, idle_days=14,
                       enable_time=decay, enable_capacity=capacity, enable_conflict=conflict,
                       now=now, lru_k=k)
        store.checkpoint()
        stats = store.stats()
        retained = {name for name, mid in ids.items() if mid in stats["index_ids"]}
        if "0" not in retained:
            raise ValueError("Protected record was evicted")
        tests = []
        for name, mid in ids.items():
            historical = name in ("1", "2")
            for archive in (False, True):
                r = store.query(user, session, texts[name], now=now, top_k=1,
                                as_of=START+20*DAY if historical else now, include_archived=archive,
                                record_access=False, token_budget=2000, weights=(1,0,0,0))
                hit = bool(r["memories"]) and r["memories"][0]["id"] == mid
                tests.append(dict(target=name, history=historical, archive=archive, hit=hit))
        return dict(group=group, policy=policy, inputs=18, accesses=7, before=before,
                    after=stats["bytes_by_type"], active=stats["active"], retained=sorted(retained),
                    status=stats["statuses"], tests=tests)


def main(out):
    out.mkdir(parents=True)
    save(out / "protocol.json", dict(policies=POLICIES, script=sha(Path(__file__)), source=source_hashes()))
    rows = [run(g, p) for g in range(8) for p in POLICIES]
    save_rows(out / "runs.jsonl", rows)
    result = {}
    for policy in POLICIES:
        samples = [r for r in rows if r["policy"] == policy]
        tests = [q for r in samples for q in r["tests"]]
        result[policy] = dict(active=sum(r["active"] for r in samples),
            archived=sum(r["status"].get("archived", 0) for r in samples),
            before=sum(r["before"]["total"] for r in samples), after=sum(r["after"]["total"] for r in samples),
            bytes_per_write=mean(r["after"]["total"]/18 for r in samples),
            hot=sum(len(set(r["retained"]) & {"3","4"}) for r in samples),
            current=sum(q["hit"] for q in tests if not q["history"] and not q["archive"]),
            past=sum(q["hit"] for q in tests if q["history"] and not q["archive"]),
            expanded=sum(q["hit"] for q in tests if q["archive"]))
    save(out / "summary.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
