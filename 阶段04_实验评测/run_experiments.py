"""Reproducible mechanism experiments. Expected labels never enter storage calls.

These experiments do not claim neural semantic retrieval or LLM answer generation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "阶段03_系统实现"))
DATA = HERE / "data" / "campus_memory.jsonl"


def store_class():
    from memory_system import MemoryStore
    return MemoryStore


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def environment():
    deps = {}
    for name in ["numpy", "hnswlib", "requests", "sentence-transformers", "pytest"]:
        try:
            deps[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            deps[name] = None
    return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                python=sys.version, machine=platform.machine(), processor=platform.processor(),
                logical_cpus=os.cpu_count(), dependencies=deps, vector_backend="hash",
                semantic_limitation="hash backend is lexical/character approximation, not neural semantics",
                qa_limitation="deterministic structured selector, not LLM QA",
                data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest())


def output_dir(command):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = HERE / "results" / f"{stamp}_{command}_{uuid.uuid4().hex[:6]}"
    path.mkdir(parents=True)
    json_write(path / "environment.json", environment())
    source=path/"source_snapshot"
    source.mkdir()
    for p in (ROOT/"阶段03_系统实现"/"memory_system").glob("*.py"):
        shutil.copyfile(p,source/p.name)
    shutil.copyfile(Path(__file__),source/"run_experiments.py")
    shutil.copyfile(HERE/"generate_dataset.py",source/"generate_dataset.py")
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob("*.py")}
    json_write(path/"source_hashes.json",hashes)
    return path


def memory_id(value):
    if not isinstance(value, dict):
        return None
    for key in ["id", "memory_id"]:
        if value.get(key):
            return str(value[key])
    if isinstance(value.get("memory"), dict):
        return memory_id(value["memory"])
    return None


def unwrap_memory(value):
    if isinstance(value, dict) and isinstance(value.get("memory"), dict):
        return {**value["memory"], **{k: v for k, v in value.items() if k != "memory"}}
    return value


def values_from_query(result):
    if isinstance(result, dict):
        return [unwrap_memory(x) for x in result.get("memories", result.get("results", []))]
    return [unwrap_memory(x) for x in result]


def normalize(value):
    return "".join(str(value).split()).strip("。.!！?？")


def in_time(memory, as_of):
    if not as_of:
        return True
    start = str(memory.get("valid_from") or "")[:10]
    end = str(memory.get("valid_to") or "")[:10]
    target = str(as_of)[:10]
    return (not start or start <= target) and (not end or target < end)


def rule_answer(memories, selector, as_of):
    candidates = [m for m in memories if m.get("subject") == selector["subject"]
                  and m.get("predicate") == selector["predicate"] and in_time(m, as_of)]
    if not candidates:
        return ""
    # Retrieval order is authoritative; this selector does not consult expected labels.
    return str(candidates[0].get("object", ""))


def percentile(values, p):
    if not values:
        return None
    xs = sorted(values)
    index = (len(xs)-1) * p
    lo, hi = math.floor(index), math.ceil(index)
    return xs[lo] + (xs[hi]-xs[lo])*(index-lo)


def summarize(rows):
    by_category = {}
    for category in sorted({r["category"] for r in rows}):
        selected = [r for r in rows if r["category"] == category]
        by_category[category] = dict(n=len(selected), rule_answer_accuracy=statistics.mean(r["correct"] for r in selected),
                                     evidence_recall=statistics.mean(r["evidence_recall"] for r in selected if r["evidence_recall"] is not None)
                                     if any(r["evidence_recall"] is not None for r in selected) else None)
    relevant = [r for r in rows if r["evidence_recall"] is not None]
    rejects = [r for r in rows if r["unanswerable"]]
    latency = [r["query_ms"] for r in rows]
    return dict(n=len(rows), rule_answer_accuracy=statistics.mean(r["correct"] for r in rows) if rows else None,
                evidence_recall=statistics.mean(r["evidence_recall"] for r in relevant) if relevant else None,
                unanswerable_false_answer_rate=statistics.mean(bool(r["answer"]) for r in rejects) if rejects else None,
                isolation_leaks=sum(r["isolation_leak"] for r in rows),
                query_ms_mean=statistics.mean(latency) if latency else None,
                query_ms_p50=percentile(latency,.5), query_ms_p95=percentile(latency,.95), query_ms_p99=percentile(latency,.99),
                categories=by_category)


def accessible_event(event, user_id, session_id, as_of):
    m = event["write"]
    return (m.get("shared", False) or event["session_id"] == session_id) and in_time(m, as_of)


def history_candidates(events, query, recent=None):
    candidates = []
    for event in reversed(events):
        if not accessible_event(event, "", query["session_id"], query.get("as_of")):
            continue
        m = dict(event["write"], content=event["content"], session_id=event["session_id"], id=event["event_id"])
        if any(x.get("subject") == m.get("subject") and x.get("predicate") == m.get("predicate") for x in candidates):
            continue
        candidates.append(m)
        if recent and len(candidates) >= recent:
            break
    budget = query.get("token_budget", 1000)
    chosen, used = [], 0
    for m in candidates:
        # Conservative character bound for this local baseline; report as such.
        cost = len(m["content"]) + len(str(m.get("subject", ""))) + 10
        if used + cost <= budget:
            chosen.append(m); used += cost
    return chosen


def evaluate(split, work, variant="full", weights=(.55,.2,.15,.1), limit=None):
    MemoryStore = store_class()
    groups = [g for g in records(DATA) if g["split"] == split]
    if limit:
        groups = groups[:limit]
    rows = []
    for group in groups:
        path = work / group["group_id"]
        store = MemoryStore(path, vector_backend="hash")
        applied = 0
        id_to_events = defaultdict(set)
        try:
            foreign = group.get("adversary_event")
            if foreign:
                foreign_result = store.write(foreign["user_id"],foreign["session_id"],foreign["content"],**foreign["write"])
                id_to_events[memory_id(foreign_result)].add(foreign["event_id"])
            for q in sorted(group["queries"], key=lambda x: x["after_event"]):
                while applied < q["after_event"]:
                    event = group["events"][applied]
                    write_options = dict(event["write"])
                    if variant == "no_dedup":write_options["deduplicate"] = False
                    if variant == "no_conflict":write_options["resolve_conflicts"] = False
                    result = store.write(group["user_id"], event["session_id"], event["content"], **write_options)
                    mid = memory_id(result)
                    if not mid:
                        raise RuntimeError(f"Write returned no id: {result!r}")
                    id_to_events[mid].add(event["event_id"])
                    applied += 1
                query = dict(q["query"])
                session_id = query.pop("session_id")
                text = query.pop("text")
                tick = time.perf_counter()
                if variant in ("recent2", "history_budget"):
                    memories = history_candidates(group["events"][:applied], q["query"], 2 if variant == "recent2" else None)
                    returned_events = {m["id"] for m in memories}
                    snapshot_seq = None
                else:
                    options = dict(query, weights=weights, record_access=False)
                    if variant == "no_frequency":options["weights"]=(.55/.9,.2/.9,.15/.9,0)
                    if variant not in ("full","no_frequency","no_dedup","no_conflict"):
                        options.update(ablation_options(store, variant))
                    result = store.query(group["user_id"], session_id, text, **options)
                    memories = values_from_query(result)
                    snapshot_seq = result.get("snapshot_seq") if isinstance(result, dict) else None
                    returned_events = set().union(*(id_to_events.get(memory_id(m), set()) for m in memories)) if memories else set()
                elapsed = (time.perf_counter()-tick)*1000
                answer = rule_answer(memories, q["answer_selector"], q["query"].get("as_of"))
                expected = q["expected"]
                need = set(expected["evidence_events"])
                rows.append(dict(group_id=group["group_id"], split=split, query_id=q["query_id"], category=q["category"],
                                 after_event=applied, question=text, as_of=q["query"].get("as_of"), variant=variant,
                                 answer=answer, expected=expected["answer"], correct=normalize(answer)==normalize(expected["answer"]),
                                 unanswerable=expected["unanswerable"], evidence_recall=len(need & returned_events)/len(need) if need else None,
                                 returned_events=sorted(returned_events), expected_events=sorted(need),
                                 isolation_leak=bool(returned_events & (set(expected["forbidden_events"]) | ({foreign["event_id"]} if foreign else set()))),
                                 snapshot_seq=snapshot_seq, query_ms=elapsed, returned_memories=memories))
        finally:
            store.close()
    return rows


def ablation_options(store, variant):
    # Support only explicitly exposed implementation parameters; never silently run full instead.
    signature = inspect.signature(store.query)
    if "enable_semantic" in signature.parameters:
        mapping={"vector_only":dict(enable_semantic=True,enable_lexical=False,enable_structure=False),
                 "no_graph":dict(enable_structure=False),"no_literal":dict(enable_lexical=False),
                 "no_mmr":dict(enable_mmr=False)}
        if variant in mapping:return mapping[variant]
    if "routes" in signature.parameters:
        mapping = {"vector_only": ("vector",), "no_graph": ("vector", "literal"), "no_literal": ("vector", "graph")}
        if variant in mapping:
            return {"routes": mapping[variant]}
    if "use_mmr" in signature.parameters and variant == "no_mmr":
        return {"use_mmr": False}
    if "ablation" in signature.parameters:
        return {"ablation": variant}
    raise NotImplementedError(f"query API exposes no supported switch for {variant}")


def save_rows(out, rows):
    (out/"raw_queries.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,default=str)+"\n" for r in rows),encoding="utf-8")
    fields = ["group_id", "split", "query_id", "category", "after_event", "variant", "answer", "expected", "correct", "unanswerable", "evidence_recall", "isolation_leak", "query_ms"]
    with (out/"queries.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)


def run_baseline(args, out):
    summaries={}
    allrows=[]
    for variant in ["recent2", "history_budget", "vector_only", "full"]:
        try:
            rows=evaluate(args.split,out/"work"/variant,variant,limit=args.limit)
            summaries[variant]=summarize(rows);allrows.extend(rows)
        except NotImplementedError as exc:
            summaries[variant]={"status":"unsupported", "reason":str(exc)}
    save_rows(out,allrows)
    return dict(experiment="baseline",split=args.split,results=summaries,
                baseline_budget_note="history baselines use conservative character cost; engine uses its published token estimator; not an exact tokenizer-matched LLM comparison")


def run_ablation(args, out):
    summaries={};allrows=[]
    for variant in ["full","no_graph","no_literal","no_mmr","no_frequency","no_dedup","no_conflict"]:
        try:
            rows=evaluate(args.split,out/"work"/variant,variant,limit=args.limit)
            summaries[variant]=summarize(rows);allrows.extend(rows)
        except NotImplementedError as exc:
            summaries[variant]={"status":"unsupported","reason":str(exc)}
    save_rows(out,allrows)
    return dict(experiment="ablation",split=args.split,results=summaries)


def run_weights(args,out):
    if args.split != "dev":
        raise ValueError("Weights may be compared only on dev. Freeze a choice before separate test evaluation.")
    summaries=[];allrows=[]
    for weights in [(1,0,0,0),(.55,.2,.15,.1),(.4,.3,.2,.1),(.4,.1,.4,.1),(.4,.1,.1,.4)]:
        label="_".join(str(x) for x in weights)
        rows=evaluate("dev",out/"work"/label,weights=weights,limit=args.limit)
        for r in rows:r["weights"]=weights
        allrows.extend(rows);summaries.append(dict(weights=weights,metrics=summarize(rows)))
    save_rows(out,allrows)
    return dict(experiment="weights",split="dev",results=summaries,selection="not automatically optimized on test")


def dir_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def get_stats(store):
    if hasattr(store,"stats"):
        result=store.stats()
        return result if isinstance(result,dict) else {"value":str(result)}
    return {"status":"stats API unavailable"}


def run_scale(args,out):
    MemoryStore=store_class();rows=[]
    for n in args.sizes:
        for repeat in range(args.repeats):
            path=out/"work"/f"n{n}_r{repeat}";store=MemoryStore(path,vector_backend="hash")
            tick=time.perf_counter()
            try:
                for i in range(n):
                    store.write("scale","A",f"Synthetic course item {i} uses building B{i%41}.",
                                subject=f"Course{i}",predicate="building",object=f"B{i%41}",shared=True,importance=.5)
                write_sec=time.perf_counter()-tick
                rng=random.Random(2026+repeat);lat=[]
                for i in [rng.randrange(n) for _ in range(args.queries)]:
                    start=time.perf_counter()
                    store.query("scale","B",f"Course{i} building",entity=f"Course{i}",record_access=False,token_budget=6000)
                    lat.append((time.perf_counter()-start)*1000)
                store.checkpoint()
                rows.append(dict(n=n,repeat=repeat,queries=len(lat),write_seconds=write_sec,
                                 writes_per_second=n/write_sec,query_ms_mean=statistics.mean(lat),
                                 query_ms_p50=percentile(lat,.5),query_ms_p95=percentile(lat,.95),query_ms_p99=percentile(lat,.99),
                                 bytes=dir_bytes(path),bytes_per_written_turn=dir_bytes(path)/n,stats=get_stats(store)))
                json_write(out/"raw_scale.json",rows)
            finally:store.close()
    json_write(out/"raw_scale.json",rows)
    return dict(experiment="scale",results=rows,scope="synthetic throughput/latency only; not QA quality",repeats=args.repeats)


def call_maintenance(store, max_active):
    params=inspect.signature(store.maintain).parameters
    kwargs={}
    if "max_active" in params:kwargs["max_active"]=max_active
    elif "capacity" in params:kwargs["capacity"]=max_active
    elif "max_active_per_partition" in params:kwargs["max_active_per_partition"]=max_active
    else:raise NotImplementedError("No supported capacity parameter exposed by maintain")
    return store.maintain("forget","A",**kwargs,enable_time=False,enable_conflict=False,shared=True)


def run_forgetting(args,out):
    MemoryStore=store_class();rows=[]
    for cap in [10,30,60]:
        path=out/"work"/f"capacity{cap}";store=MemoryStore(path,vector_backend="hash")
        protected=[]
        try:
            for i in range(60):
                result=store.write("forget","A",f"Synthetic topic {i}: value V{i}.",subject=f"Topic{i}",predicate="value",object=f"V{i}",
                                   shared=True,importance=1.0 if i<3 else .2,protected=i<3,permanent=i<3,topic=f"theme{i//10}")
                if i<3:protected.append(memory_id(result))
            before=dict(bytes=dir_bytes(path),stats=get_stats(store))
            result=call_maintenance(store,cap)
            after=dict(bytes=dir_bytes(path),stats=get_stats(store))
            found=[]
            for i in range(3):
                q=store.query("forget","B",f"Topic{i} value",entity=f"Topic{i}",record_access=False,token_budget=6000)
                found.extend(memory_id(m) for m in values_from_query(q))
            snapshot=store.snapshot()
            protected_retained=sum(mid in snapshot.memories and snapshot.memories[mid].status=="active" for mid in protected)
            store.checkpoint()
            after_checkpoint=dict(bytes=dir_bytes(path),stats=get_stats(store))
            rows.append(dict(capacity=cap,before=before,after=after,maintenance=result,
                             after_checkpoint=after_checkpoint,protected_retained=protected_retained,
                             protected_recalled=sum(mid in found for mid in protected),protected_total=len(protected)))
        finally:store.close()
    json_write(out/"raw_forgetting.json",rows)
    return dict(experiment="forgetting",results=rows,
                limitation="capacity/protection smoke experiment only; no LLM summary faithfulness score and no claim of complete forgetting-strategy comparison")


def recovery_worker(path):
    MemoryStore=store_class();path=Path(path);path.mkdir(parents=True,exist_ok=True)
    store=MemoryStore(path/"store",segment_bytes=2048,checkpoint_every=17,vector_backend="hash")
    (path/"ready").write_text("ready",encoding="ascii")
    with (path/"ack.jsonl").open("a",encoding="utf-8",buffering=1) as f:
        for i in range(10000):
            result=store.write("recovery","A",f"Recovery record {i}",subject=f"Record{i}",predicate="value",object=str(i),shared=True)
            f.write(json.dumps(dict(i=i,id=memory_id(result)))+"\n");f.flush();os.fsync(f.fileno())
    store.close()


def run_recovery(args,out):
    MemoryStore=store_class();rng=random.Random(20261126);rows=[]
    for trial in range(args.trials):
        path=out/"work"/f"trial{trial}";path.mkdir(parents=True)
        with (path/"worker_stderr.txt").open("w",encoding="utf-8") as err:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"_worker",str(path.resolve())],stdout=subprocess.DEVNULL,stderr=err)
            deadline=time.monotonic()+30
            while not (path/"ready").exists() and proc.poll() is None and time.monotonic()<deadline:
                time.sleep(.02)
            if not (path/"ready").exists():
                if proc.poll() is None:proc.kill();proc.wait()
                raise RuntimeError(f"Recovery worker did not become ready; see {path/'worker_stderr.txt'}")
            delay=rng.uniform(.12,.45);time.sleep(delay)
            proc.kill();proc.wait(timeout=10)
        lines=(path/"ack.jsonl").read_text(encoding="utf-8").splitlines() if (path/"ack.jsonl").exists() else []
        acks=[]
        for line in lines:
            try:acks.append(json.loads(line))
            except json.JSONDecodeError:pass
        tick=time.perf_counter();store=MemoryStore(path/"store",vector_backend="hash")
        recover_ms=(time.perf_counter()-tick)*1000
        missing=[];duplicates=[];content_mismatch=[];index_missing=[];retrieval_missing=[];wide_budget_retrieval_missing=[]
        try:
            snapshot=store.snapshot()
            stats=get_stats(store)
            index_ids=set(stats.get("index_ids",[]))
            for ack in acks:
                memory=snapshot.memories.get(ack["id"])
                if memory is None:missing.append(ack)
                elif not (memory.user_id=="recovery" and memory.session_id=="A" and memory.shared is True
                          and memory.subject==f"Record{ack['i']}" and memory.predicate=="value"
                          and memory.object==str(ack["i"]) and memory.content==f"Recovery record {ack['i']}"):
                    content_mismatch.append(ack)
                if ack["id"] not in index_ids:index_missing.append(ack)
                same=[m for m in snapshot.memories.values() if m.user_id=="recovery" and m.shared
                      and m.subject==f"Record{ack['i']}" and m.predicate=="value" and m.object==str(ack["i"])]
                if len(same)>1:duplicates.append(ack)
                result=store.query("recovery","A",f"Record{ack['i']} value",entity=f"Record{ack['i']}",record_access=False,top_k=100)
                matches=[m for m in values_from_query(result) if m.get("subject")==f"Record{ack['i']}" and m.get("object")==str(ack['i'])]
                if not matches:retrieval_missing.append(ack)
                wide=store.query("recovery","A",f"Record{ack['i']} value",entity=f"Record{ack['i']}",record_access=False,
                                 top_k=max(100,len(snapshot.memories)),candidate_count=max(100,len(snapshot.memories)),token_budget=1000000)
                if not any(m.get("id")==ack["id"] for m in values_from_query(wide)):
                    wide_budget_retrieval_missing.append(ack)
            rows.append(dict(trial=trial,kill_delay_seconds=delay,worker_returncode=proc.returncode,acknowledged=len(acks),
                             missing=missing,content_or_scope_mismatch=content_mismatch,index_missing=index_missing,
                             duplicate_records=duplicates,default_budget_retrieval_missing=retrieval_missing,
                             wide_budget_retrieval_missing=wide_budget_retrieval_missing,
                             recovery_ms=recover_ms,stats=stats,
                             passed=bool(acks) and not missing and not duplicates and not content_mismatch and not index_missing))
        finally:store.close()
    json_write(out/"raw_recovery.json",rows)
    return dict(experiment="recovery",method="independent process terminated with subprocess.kill; ack fsynced after write returns; authoritative snapshot id/content/scope and index checks; retrieval diagnostic separate",results=rows,
                limitation="random wall-clock termination; not exhaustive torn-sector, hardware power-loss, or every-instruction crash enumeration")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd in ["baseline","ablation","weights"]:
        p=sub.add_parser(cmd);p.add_argument("--split",choices=["dev","test"],default="dev" if cmd=="weights" else "test");p.add_argument("--limit",type=int)
    p=sub.add_parser("scale");p.add_argument("--sizes",type=lambda s:[int(x) for x in s.split(',')],default=[100,1000]);p.add_argument("--repeats",type=int,default=3);p.add_argument("--queries",type=int,default=30)
    sub.add_parser("forgetting")
    p=sub.add_parser("recovery");p.add_argument("--trials",type=int,default=3)
    p=sub.add_parser("_worker");p.add_argument("path")
    args=parser.parse_args()
    if args.command=="_worker":return recovery_worker(args.path)
    if not DATA.exists():raise RuntimeError("Run generate_dataset.py first")
    out=output_dir(args.command)
    json_write(out/"arguments.json",vars(args))
    try:
        fn=globals()["run_"+args.command]
        result=fn(args,out)
        result.update(status="completed",output=str(out),data_sha256=json.loads((out/"environment.json").read_text(encoding="utf-8"))["data_sha256"])
    except Exception as exc:
        import traceback
        result=dict(status="failed",error=repr(exc),traceback=traceback.format_exc(),output=str(out))
        json_write(out/"summary.json",result);print(json.dumps(result,ensure_ascii=False,indent=2));raise
    json_write(out/"summary.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))


if __name__=="__main__":main()
