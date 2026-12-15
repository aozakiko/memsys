"""Paired checkpoint modes on the same V10 store, in separate processes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v11"))
from mixed import APP, SOURCE, MemoryStore, digest, key, query, stats, save, clock, fingerprint


def load(path):
    return json.loads(path.read_text("utf8"))


class MeasuredStore(MemoryStore):
    def _stage_checkpoint(self, state):
        self.started=clock()
        return super()._stage_checkpoint(state)

    def _publish_checkpoint(self, cut, temp):
        t=clock()
        result=super()._publish_checkpoint(cut,temp)
        self.measurements.append(dict(target=cut[0].seq, latest=self._state.seq,
             total_ms=(clock()-self.started)*1000, publish_ms=(clock()-t)*1000))
        return result


def measure(out,mode):
    out.mkdir(parents=True)
    source=SOURCE/"db/checkpoint.json"
    save(out/"config.json", dict(mode=mode, python=sys.version, checkpoint=digest(source),
         code={p.name:digest(p) for p in [Path(__file__),HERE.parent/"v11/mixed.py",
                                         *sorted((APP/"memory_system").glob("*.py"))]}))
    with TemporaryDirectory(dir=out) as tmp:
        shutil.copyfile(source,Path(tmp)/source.name)
        with MeasuredStore(tmp,background_checkpoint=mode=="background") as s:
            s.measurements=[]
            first=s.snapshot()
            assert first.seq==200 and fingerprint(first)==load(SOURCE/"before.json")["fingerprint"]
            query(s,0)
            rows, writes=[],[]
            start=clock()
            for step in range(1,131):
                if step in (32,96):
                    name=key(step)
                    t=clock()
                    result=s.write("student","study",name+" NEW",subject=name,predicate="教室",
                                   object="NEW",correction=True,now=100101+step)
                    assert result["action"]=="updated"
                    writes.append(dict(step=step,ms=(clock()-t)*1000,id=result["id"]))
                row=query(s,100+step,True)
                assert len(row["hits"])==5
                row.update(step=step,trigger=row["seq"]+1 in (264,328))
                rows.append(row)
                if row["trigger"] or step in (32,96):
                    print(mode,step,row["seq"]+1,row["ms"],flush=True)
            elapsed=clock()-start
            published=s.wait_for_checkpoint(180)
            drained=clock()-start
            assert published>=328
            latest=s.snapshot()
            assert latest.seq==332 and len(latest.memories)==100002
            assert sum(m.access_count for m in latest.memories.values())==650
            assert sum(m.access_count for m in first.memories.values())==0
            for w in writes:
                mem=latest.memories[w["id"]]
                assert mem.object=="NEW" and latest.memories[mem.replaces[0]].status=="superseded"
            assert {r["seq"]+1 for r in rows if r["trigger"]}=={264,328}
            save(out/"rows.json",rows)
            summary=dict(all=stats(rows),writes=writes,elapsed_s=elapsed,drained_s=drained,
                 checkpoints=list(s.measurements),triggers=[r["ms"] for r in rows if r["trigger"]],
                 ordinary=stats([r for r in rows if not r["trigger"] and r["step"] not in (32,96)]),
                 bytes=s.stats()["bytes_by_type"],published=published)
            print(summary,flush=True)
            save(out/"summary.json",summary)
            t=clock()
        summary["close_s"]=clock()-t
        with MemoryStore(tmp) as db:
            view=db.snapshot()
            assert view.memories==latest.memories and view.seq==latest.seq and view.events==latest.events
            summary.update(verified=view.seq,records=len(view.memories),recovery_s=db.recovery_seconds)
            save(out/"summary.json",summary)


def compare(root):
    a,b=[root/mode for mode in ("sync","background")]
    configs=[load(f/"config.json") for f in (a,b)]
    assert configs[0]["checkpoint"]==configs[1]["checkpoint"]
    assert configs[0]["code"]==configs[1]["code"]
    runs=[]
    for folder in (a,b):
        summary=load(folder/"summary.json")
        assert summary["verified"]==332
        assert [c["target"] for c in summary["checkpoints"]]==[264,328]
        text=(folder/"rows.json").read_text("utf8")
        for w in summary["writes"]:
            text=text.replace(w["id"],"correction_"+str(w["step"]))
        runs.append(json.loads(text))
    assert len(runs[0])==len(runs[1])==130
    for x,y in zip(*runs):
        for k in x.keys()-{"ms","filter_ms","checkpoint"}:
            assert x[k]==y[k],(x["step"],k)
    save(root/"comparison.json",dict(pairs=len(runs[0]),checkpoint=configs[0]["checkpoint"],
                                    sync=load(a/"summary.json"),background=load(b/"summary.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--mode",choices=["sync","background","compare"])
    args=parser.parse_args()
    if args.mode=="compare":
        compare(args.out)
    elif args.mode:
        measure(args.out/args.mode,args.mode)
    else:
        for mode in ("sync","background"):
            subprocess.run([sys.executable,"-X","utf8",__file__,str(args.out),"--mode",mode],check=True)
        compare(args.out)
