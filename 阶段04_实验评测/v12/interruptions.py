"""Stop only child processes created here. Verify ACKs outside their store."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time

APP=Path(__file__).resolve().parents[2]/"阶段03_系统实现"
sys.path.insert(0,str(APP))
from memory_system import MemoryStore

POINTS=("checkpoint_before_replace","checkpoint_after_replace",
        "checkpoint_after_segments","checkpoint_after_wal")


def mark(folder,name):
    (folder/name).touch()


def child(folder,point):
    release=threading.Event()
    class Worker(MemoryStore):
        def _stage_checkpoint(self,state):
            if state.seq==8:
                if not release.wait(20):
                    raise TimeoutError("Writer did not advance")
            return super()._stage_checkpoint(state)

        def _failpoint(self,name):
            if name==point:
                mark(folder,"stop")
                raise_timeout=threading.Event()
                raise_timeout.wait(60)
                raise TimeoutError(name)

    with Worker(folder/"db",checkpoint_every=8,segment_bytes=5000,background_checkpoint=True) as s:
        with (folder/"acks").open("ab") as stream:
            for seq in range(1,501):
                subject="course" if seq in (1,9) else f"lab{seq}"
                result=s.write("student","study",f"{subject} R{seq}",subject=subject,predicate="room",
                               object=f"R{seq}",correction=seq==9,now=seq)
                assert result["seq"]==seq
                entry=json.dumps([seq,result["id"],subject]).encode()+b"\n"
                stream.write(entry)
                stream.flush()
                os.fsync(stream.fileno())
                if seq==11:
                    release.set()
                    if point=="random":
                        mark(folder,"stop")
                    else:
                        s.wait_for_checkpoint(30)
                        raise AssertionError("Missed stop point")
        threading.Event().wait(30)


def trial(folder,point,delay_ms):
    folder.mkdir()
    worker=subprocess.Popen([sys.executable,"-X","utf8",__file__,str(folder),"--child",point],
                            stderr=subprocess.PIPE)
    try:
        end=time.monotonic()+40
        while not (folder/"stop").exists():
            if worker.poll() is not None or time.monotonic()>end:
                raise RuntimeError((point,worker.poll()))
            time.sleep(.002)
        time.sleep(delay_ms/1000)
        assert worker.poll() is None
    finally:
        if worker.poll() is None:
            worker.kill()
        _,errors=worker.communicate(timeout=15)
    assert not errors,errors.decode("utf8",errors="replace")
    assert worker.returncode==(1 if os.name=="nt" else -signal.SIGKILL),worker.returncode
    raw=(folder/"acks").read_bytes()
    ack=[json.loads(line) for line in raw.split(b"\n")[:-1]]
    assert len(ack)>=11 and [a[0] for a in ack]==list(range(1,len(ack)+1))
    start=time.perf_counter()
    with MemoryStore(folder/"db",checkpoint_every=0) as s:
        opened=(time.perf_counter()-start)*1000
        snap=s.snapshot()
        assert len(ack)<=snap.seq<=len(ack)+1 and len(snap.memories)==snap.seq
        for seq,mid,subject in ack:
            m=snap.memories[mid]
            assert (m.subject,m.object,m.content)==(subject,f"R{seq}",f"{subject} R{seq}")
        assert snap.memories[ack[0][1]].valid_to==9
        assert ack[0][1] in snap.memories[ack[8][1]].replaces
        for instant,expected in [(8,"R1"),(9,"R9")]:
            for backend in ("indexed","scan"):
                res=s.query("student","study","course",entity="course",now=instant,temporal_backend=backend,
                            record_access=False,enable_semantic=False,enable_lexical=False,token_budget=6000)
                assert [m["object"] for m in res["memories"]]==[expected]
        late=s.query("student","study","lab11",entity="lab11",now=20,record_access=False,token_budget=6000)
        assert ack[10][1] in {m["id"] for m in late["memories"]}
        assert set(s.stats()["index_ids"])==set(snap.memories)
        assert set(s._get_index(snap,"student","study").vectors)==set(snap.memories)
        assert set(s._get_lexical_index(snap,"student","study").lengths)==set(snap.memories)
        return dict(point=point,delay_ms=delay_ms,ack=len(ack),recovered=snap.seq,open_ms=opened,
                    published=s.stats()["checkpoint"]["published"],ids=[r[1] for r in ack])


def main(out):
    rng=random.Random(1201)
    out.mkdir(parents=True)
    runs=[]
    with TemporaryDirectory(dir=out) as tmp:
        for i,point in enumerate([*POINTS]*3+["random"]*12):
            row=trial(Path(tmp)/str(i),point,rng.randint(1,65) if point=="random" else 0)
            if point!="random":
                assert row["published"]==(0 if point==POINTS[0] else 8)
                assert row["ack"]==row["recovered"]==11
            runs.append(row)
            print(i+1,point,row["ack"],row["recovered"],flush=True)
            (out/"runs.json").write_text(json.dumps(runs,indent=2),"utf8")
    stats={}
    for tag,group in [("boundaries",runs[:12]),("random",runs[12:]),("all",runs)]:
        stats[tag]=dict(n=len(group),confirmed=sum(r["ack"] for r in group),
                        recovered=sum(r["recovered"] for r in group),
                        median_open_ms=statistics.median(r["open_ms"] for r in group),
                        max_open_ms=max(r["open_ms"] for r in group))
    print(stats)
    stats["code"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [Path(__file__),*sorted((APP/"memory_system").glob("*.py"))]}
    (out/"summary.json").write_text(json.dumps(stats,indent=2),"utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--child",choices=[*POINTS,"random"])
    args=parser.parse_args()
    if args.child:
        child(args.out,args.child)
    else:
        main(args.out)
