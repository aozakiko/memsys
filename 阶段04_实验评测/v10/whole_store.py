"""Whole-store stress run with deterministic, disjoint campus facts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

APP = Path(__file__).resolve().parents[2] / "阶段03_系统实现"
sys.path.insert(0, str(APP))
from memory_system import MemoryStore

clock = time.perf_counter


def key(i):
    return f"LAB{i:06d}"


class Roster:
    name = "lab_roster"

    def extract(self, text, user_id, now=None):
        for line in text.splitlines():
            subject, room = line.split()
            yield dict(subject=subject, predicate="教室", object=room, content=line, kind="fact")


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def fingerprint(snapshot):
    digest = hashlib.sha256()
    for mid, m in sorted(snapshot.memories.items()):
        digest.update((mid + m.content + m.status + m.session_id + str(m.version)).encode())
    return digest.hexdigest()


def build(path, n, batch):
    samples = []
    with MemoryStore(path/"db", extractor=Roster(), checkpoint_every=0,
                     segment_bytes=8_000_000) as store:
        for i in range(0, n, batch):
            stop = min(i+batch, n)
            text = "\n".join(f"{key(j)} R{j:06d}" for j in range(i, stop))
            t = clock()
            result = store.ingest("student", "study", text, now=i+1)
            elapsed = clock()-t
            assert len(result["results"]) == stop-i
            assert all(row["action"] == "inserted" for row in result["results"])
            samples.append(dict(records=stop, seconds=elapsed, seq=result["seq"]))
            if stop in {1000, 10000, 50000, n}:
                samples[-1]["bytes"] = store.stats()["bytes_by_type"]
                print(stop, sum(s["seconds"] for s in samples), samples[-1]["bytes"], flush=True)
                save(path/"write.json", samples)
        view = store.snapshot()
        assert len(view.memories) == n
        save(path/"before.json", dict(seq=view.seq, fingerprint=fingerprint(view)))
        t = clock()
    save(path/"close.json", dict(close_checkpoint_s=clock()-t))


def read(path, n, queries):
    before = json.loads((path/"before.json").read_text())
    t = clock()
    with MemoryStore(path/"db") as store:
        opened = clock()-t
        view = store.snapshot()
        assert len(view.memories) == n and view.seq == before["seq"]
        assert fingerprint(view) == before["fingerprint"]
        assert {m.subject for m in view.memories.values()} == {key(i) for i in range(n)}
        for m in view.memories.values():
            assert m.object == "R"+m.subject[3:] and m.user_id == "student"
            assert m.valid_from <= n and m.valid_to is None and len(m.embedding) == 256
        samples = []
        for j in range(queries+1):
            i = (j*7919 + 173) % n
            t = clock()
            answer = store.query("student", "study", key(i), now=n+1, entity=key(i),
                                 record_access=False, token_budget=6000, top_k=5, route_weight=.35)
            ms = (clock()-t)*1000
            ids = [row["subject"] for row in answer["memories"]]
            samples.append(dict(subject=key(i), hits=ids, ms=ms, eligible=answer["temporal"]["eligible_records"],
                                bytes=answer["used_tokens"], ann=answer["ann"]))
            assert samples[-1]["eligible"] == n and samples[-1]["bytes"] <= 6000
            if j % 20 == 0:
                print(j, ms, ids[:1], flush=True)
                save(path/"reads.json", samples)
        assert store.snapshot().seq == before["seq"]
        save(path/"reads.json", samples)
        stats = store.stats()
        save(path/"reopen.json", dict(open_s=opened, recovery_s=store.recovery_seconds,
             bytes=stats["bytes_by_type"], events=stats["timeline_events"], checked=n, seq=view.seq))


def run(args):
    p = args.out
    p.mkdir(parents=True)
    save(p/"config.json", dict(n=args.n, batch=args.batch, queries=args.queries, python=sys.version,
         platform=platform.platform(), clock="perf_counter", source={
             f.name:hashlib.sha256(f.read_bytes()).hexdigest()
             for f in [Path(__file__), APP/"memory_system/store.py", APP/"memory_system/vector.py"]}))
    for phase in ["build","read"]:
        subprocess.run([sys.executable, "-X", "utf8", __file__, *sys.argv[1:], "--phase", phase],
                       check=True)
    def load(name):
        return json.loads((p/(name+".json")).read_text("utf8"))
    write, rows = load("write"), load("reads")
    warm = rows[1:]
    times = [r["ms"] for r in warm]
    result = dict(**load("close"), **load("reopen"), write_s=sum(r["seconds"] for r in write),
                  cold_ms=rows[0]["ms"], mean_ms=statistics.mean(times), median_ms=statistics.median(times),
                  p99_ms=statistics.quantiles(times,n=100,method="inclusive")[98],
                  warm=len(warm), top1=sum(r["subject"] in r["hits"][:1] for r in warm),
                  top5=sum(r["subject"] in r["hits"] for r in warm))
    print(result)
    save(p/"summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase", choices=("build","read"))
    parser.add_argument("--n", type=int, default=100000)
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--queries", type=int, default=100)
    args = parser.parse_args()
    if args.n < 1 or args.batch < 1 or args.queries < 2:
        parser.error("Use positive size, batch and at least two queries")
    if args.phase == "build":
        build(args.out,args.n,args.batch)
    elif args.phase == "read":
        read(args.out,args.n,args.queries)
    else:
        run(args)
