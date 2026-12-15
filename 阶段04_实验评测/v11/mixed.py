"""Run baseline and revised versions separately against identical checkpoint bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"v10"))
APP = Path(os.environ.get("MEMSYS_SOURCE",ROOT.parent/"阶段03_系统实现"))
sys.path.insert(0,str(APP))
from memory_system import MemoryStore
from whole_store import key, fingerprint, save

clock = time.perf_counter
SOURCE = ROOT/"v10/scale100k"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def query(store, j, write=False):
    subject = key((j*7919+173)%100000)
    t = clock()
    r = store.query("student","study",subject,entity=subject,now=100001+j,
                    record_access=write,token_budget=6000,top_k=5,route_weight=.35)
    ms = (clock()-t)*1000
    assert r["used_tokens"] <= 6000 and r["temporal"]["eligible_records"] == 100000
    hits = [m["subject"] for m in r["memories"]]
    return dict(subject=subject, hits=hits, ms=ms, seq=r["snapshot_seq"],
                filter_ms=r["temporal"]["latency_ms"], candidates=r["candidate_count"],
                checkpoint=store._last_checkpoint, package=r["memories"], used=r["used_tokens"])


def stats(rows):
    values = [r["ms"] for r in rows]
    return dict(n=len(rows), mean=statistics.mean(values), median=statistics.median(values),
                p99=statistics.quantiles(values,n=100,method="inclusive")[98],
                top1=sum(r["hits"][:1]==[r["subject"]] for r in rows),
                top5=sum(r["subject"] in r["hits"] for r in rows))


def run(out, mixed):
    source = SOURCE/"db/checkpoint.json"
    before = json.loads((SOURCE/"before.json").read_text("utf8"))
    out.mkdir(parents=True)
    save(out/"config.json",dict(checkpoint=digest(source), python=sys.version,
         code={p.name:digest(p) for p in [Path(__file__),*sorted((APP/"memory_system").glob("*.py"))]}))
    with TemporaryDirectory(dir=out) as temp:
        shutil.copyfile(source,Path(temp)/source.name)
        with MemoryStore(temp) as s:
            state = s.snapshot()
            assert state.seq==200 and len(state.memories)==100000 and fingerprint(state)==before["fingerprint"]
            cold = query(s,0)
            rows = [query(s,j) for j in range(1,101)]
            save(out/"reads.json",[cold]+rows)
            summary = dict(cold_ms=cold["ms"], warm=stats(rows))
            print(summary,flush=True)
            save(out/"summary.json",summary)

            if not mixed:
                return
            # Each read persists the accesses to its five results. 2 more commits
            # are explicit corrections; they each cause a new index generation.
            start_count = sum(m.access_count for m in state.memories.values())
            writes, accesses = [], []
            for step in range(1,131):
                if step in (32,96):
                    name = key(step)
                    t = clock()
                    result = s.write("student","study",name+" NEW",subject=name,
                                     predicate="教室",object="NEW",correction=True,now=100101+step)
                    assert result["action"]=="updated"
                    writes.append(dict(step=step,ms=(clock()-t)*1000,id=result["id"]))
                r = query(s,100+step,True)
                assert len(r["hits"])==5
                r["step"] = step
                r["checkpointed"] = r["checkpoint"]==r["seq"]+1
                accesses.append(r)
                if r["checkpointed"] or step % 32 == 0:
                    print(step,r["seq"],r["ms"],flush=True)
                    save(out/"progress.json",accesses)
            latest = s.snapshot()
            assert latest.seq==332 and sum(m.access_count for m in latest.memories.values())==start_count+650
            assert sum(m.access_count for m in state.memories.values())==start_count
            assert all(latest.memories[w["id"]].object=="NEW" for w in writes)
            summary.update(writes=writes,accesses=stats(accesses),
                           checkpoints=[r["ms"] for r in accesses if r["checkpointed"]],
                           rebuilds=[r["ms"] for r in accesses if r["step"] in (32,96)],
                           ordinary=stats([r for r in accesses if not r["checkpointed"] and r["step"] not in (32,96)]),
                           bytes=s.stats()["bytes_by_type"])
            save(out/"mixed.json",accesses)
            save(out/"summary.json",summary)
        with MemoryStore(temp) as check:
            after = check.snapshot()
            assert after.seq == latest.seq and after.memories == latest.memories
            summary.update(verified=after.seq,records=len(after.memories))
            save(out/"summary.json",summary)
            print(summary)


def compare(a,b):
    def read(p,name):
        return json.loads((p/(name+".json")).read_text("utf8"))
    assert read(a,"config")["checkpoint"]==read(b,"config")["checkpoint"]
    expected, actual = read(a,"reads"), read(b,"reads")
    assert len(expected)==len(actual)==101
    for x,y in zip(expected,actual):
        for k in x.keys()-{"ms","filter_ms"}:
            assert x[k]==y[k], (x["subject"],k)
    save(b/"comparison.json",dict(pairs=len(actual),baseline=stats(expected[1:]),revised=stats(actual[1:])))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--mixed",action="store_true")
    parser.add_argument("--baseline",type=Path)
    args=parser.parse_args()
    run(args.out,args.mixed)
    if args.baseline:
        compare(args.baseline,args.out)
