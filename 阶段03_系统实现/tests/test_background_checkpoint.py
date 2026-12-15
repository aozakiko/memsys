import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from memory_system import MemoryStore
from memory_system.store import checked


def put(store, i):
    return store.write("u","s",f"course {i}",subject=f"C{i}",predicate="room",
                       object=f"R{i}",now=i)["id"]


def pause_first(store):
    ready, release = threading.Event(), threading.Event()
    stage = store._stage_checkpoint
    def blocked(state):
        if not ready.is_set():
            ready.set()
            assert release.wait(10)
        return stage(state)
    store._stage_checkpoint = blocked
    return ready, release


def test_background_retains_wal_and_segments_beyond_cut(tmp_path):
    with MemoryStore(tmp_path, checkpoint_every=3, background_checkpoint=True) as s:
        ready, release = pause_first(s)
        ids = [put(s,i) for i in range(3)]
        assert ready.wait(5)
        try:
            with pytest.raises(TimeoutError):
                s.wait_for_checkpoint(0)
            snap = s.snapshot()
            ids.extend(put(s,i) for i in (3,4))
            assert len(snap.memories)==3 and len(s.snapshot().memories)==5
        finally:
            release.set()
        assert s.wait_for_checkpoint(10)==3
        payload = checked(json.loads((tmp_path/"checkpoint.json").read_bytes()))
        assert [m["id"] for m in payload["memories"]] == ids[:3]
        segments = list((tmp_path/"segments").glob("*.jsonl"))
        assert len(segments)==1
        for path in [*segments,tmp_path/"wal.jsonl"]:
            assert [checked(json.loads(line))["seq"] for line in path.read_bytes().splitlines()]==[4,5]
        assert s.checkpoint()["seq"]==5
    with MemoryStore(tmp_path) as s:
        assert set(s.snapshot().memories)==set(ids)


def test_missed_periods_collapse_to_latest(tmp_path):
    with MemoryStore(tmp_path,checkpoint_every=2,background_checkpoint=True) as s:
        ready, release = pause_first(s)
        for i in range(7):
            put(s,i)
        assert ready.wait(5)
        release.set()
        assert s.wait_for_checkpoint(10)==7
        assert (tmp_path/"wal.jsonl").stat().st_size==0
        assert not list((tmp_path/"segments").glob("*.jsonl"))


@pytest.mark.parametrize("operation", ["delete","close","checkpoint"])
def test_barrier_during_stage(tmp_path,operation):
    with MemoryStore(tmp_path,checkpoint_every=2,background_checkpoint=True) as s:
        ready, release = pause_first(s)
        a,b,c = [put(s,i) for i in range(3)]
        assert ready.wait(5)
        waiting = threading.Event()
        original = s._drain_checkpoint
        def drain():
            waiting.set()
            original()
        s._drain_checkpoint = drain
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(getattr(s,operation),*([b,"u","s"] if operation=="delete" else []))
            assert waiting.wait(5)
            release.set()
            future.result(10)
        disk = checked(json.loads((tmp_path/"checkpoint.json").read_bytes()))
        assert disk["seq"]==(4 if operation=="delete" else 3)
    with MemoryStore(tmp_path) as s:
        assert set(s.snapshot().memories)==({a,c} if operation=="delete" else {a,b,c})


def test_worker_io_failure_surfaces_and_durable_writes_recover(tmp_path):
    s=MemoryStore(tmp_path,checkpoint_every=1,background_checkpoint=True)
    def fail(state):
        raise OSError("injected staging failure")
    s._stage_checkpoint=fail
    confirmed=put(s,1)
    with pytest.raises(RuntimeError,match="Background checkpoint"):
        s.wait_for_checkpoint(10)
    with pytest.raises(RuntimeError,match="Background checkpoint"):
        put(s,2)
    with pytest.raises(RuntimeError,match="Background checkpoint"):
        s.close()
    with MemoryStore(tmp_path) as recovered:
        assert set(recovered.snapshot().memories)=={confirmed}


@pytest.mark.parametrize("transient", [True, False])
def test_wal_replace_sharing_conflict(tmp_path,monkeypatch,transient):
    s=MemoryStore(tmp_path,checkpoint_every=1,background_checkpoint=True)
    replace=os.replace
    attempts=[]
    def simulate(source,dest):
        if dest.name=="wal.jsonl":
            attempts.append(dest)
            if not transient or len(attempts)==1:
                error=PermissionError("sharing conflict")
                error.winerror=32
                raise error
        replace(source,dest)
    with monkeypatch.context() as patch:
        patch.setattr(os,"replace",simulate)
        mid=put(s,1)
        if transient:
            assert s.wait_for_checkpoint(10)==1
            assert len(attempts)==2
        else:
            with pytest.raises(RuntimeError,match="Background checkpoint"):
                s.wait_for_checkpoint(10)
            assert len(attempts)==5
    if transient:
        s.close()
    else:
        with pytest.raises(RuntimeError,match="Background checkpoint"):
            s.close()
    with MemoryStore(tmp_path) as reopened:
        assert list(reopened.snapshot().memories)==[mid]
