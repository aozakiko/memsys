"""Public evidence retrieval. LoCoMo uses MemoryStore; LongMemEval measures the lexical route."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from collections import defaultdict
import argparse

from campus_bench import V6
from index_bench import (HERE, APP, TransformersEmbedding, faiss, np, read_json, read_rows,
                         save, save_rows, sha, source_hashes)
from run_retrieval_v4 import trial_uuids
from memory_system import MemoryStore
from memory_system.lexical import BM25Index

EN = APP / "models/bge-small-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "
OPTIONS = dict(top_k=5, candidate_count=12, token_budget=6000, record_access=False, route_weight=.35)
VARIANTS = dict(hybrid={}, no_bm25=dict(enable_lexical=False), no_vector_route=dict(enable_semantic=False))


def long_replay(group):
    for q in group["questions"]:
        for variant, limit in (("cutoff", q["after"]), ("entire", len(group["events"]))):
            docs = {e["id"]: e["text"] for e in group["events"][:limit]}
            if len(docs) != limit:
                raise ValueError("Duplicate event identifier")
            ids = [k for k, _ in BM25Index(docs).search(q["text"], count=5)]
            yield dict(id=q["id"], variant=variant, selected=ids, after=limit)


def loco_replay(group, model, config):
    user = group["user"]
    m, build, search = config
    with (TemporaryDirectory() as tmp, patch("memory_system.store.uuid", trial_uuids()),
          MemoryStore(tmp, embedder=model, ann_backend="hnsw", hnsw_m=m, ef_construction=build,
                      ef_search=search, checkpoint_every=2000) as store):
        events = group["events"]
        store.precompute_embeddings([e["text"] for e in events])
        lookup = {}
        for e in events:
            r = store.write(user, e["session"], e["text"], kind="episode", shared=True,
                            now=e["at"], deduplicate=False)
            lookup[r["id"]] = e["id"]
        if len(lookup) != len(events):
            raise ValueError("Event coverage mismatch")
        now = max(e["at"] for e in events)
        for q in group["questions"]:
            if q["after"] != len(events):
                raise ValueError("Expected complete group history")
            for variant, options in VARIANTS.items():
                r = store.query(user, q["session"], q["text"], as_of=now, now=now, **OPTIONS, **options)
                if r["used_tokens"] > OPTIONS["token_budget"]:
                    raise ValueError("Budget exceeded")
                yield dict(id=q["id"], variant=variant, after=q["after"], ms=r["latency_ms"],
                           selected=[lookup[item["id"]] for item in r["memories"]],
                           bytes=r["used_tokens"], ann=r["ann"])


def report(rows, path):
    labels = {r["id"]: r for r in read_rows(path)}
    groups = defaultdict(list)
    for r in rows:
        gold = labels[r["id"]]
        need, seen = set(gold["evidence"]), set(r["selected"])
        kind = "review" if gold.get("unresolved") or not need else (
            "abstain" if gold["abstain"] or gold["category"] == 5 else "answerable")
        r.update(kind=kind, required=sorted(need), category=gold["category"],
                 recall=len(need & seen) / len(need) if need else None, complete=bool(need) and need <= seen)
        groups[r["variant"]].append(r)
    result = {}
    for variant, group in groups.items():
        if len(group) != len(labels) or {r["id"] for r in group} != labels.keys():
            raise ValueError("Missing or duplicated predictions")
        result[variant] = {}
        for kind in ("answerable", "abstain", "review"):
            part = [r for r in group if r["kind"] == kind]
            metrics = dict(n=len(part))
            if part and kind != "review":
                metrics.update(complete=sum(r["complete"] for r in part),
                               recall=float(np.mean([r["recall"] for r in part])))
            result[variant][kind] = metrics
    return result


def main(folder, index, out):
    out.mkdir(parents=True)
    manifest = read_json(folder / "manifest.json")
    config = read_json(index / "selected.json")["config"]
    save(out / "protocol.json", dict(source=source_hashes(), script=sha(Path(__file__)),
         input=sha(folder / "manifest.json"), hnsw=config, options=OPTIONS, variants=VARIANTS,
         long="BM25 top5 cutoff/entire", prefix=PREFIX, model=read_json(EN / "download_manifest.json"),
         model_sha=sha(EN / "model.safetensors")))
    for dataset in ("locomo", "longmemeval"):
        for name in ("input.jsonl", "labels.private.jsonl"):
            if sha(folder / dataset / name) != manifest["files"][f"{dataset}/{name}"]:
                raise ValueError("Changed input: " + name)
        if dataset == "locomo":
            model = TransformersEmbedding(EN, query_prefix=PREFIX)
            faiss.omp_set_num_threads(1)
        rows = []
        for i, g in enumerate(read_rows(folder / dataset / "input.jsonl"), 1):
            rows.extend(loco_replay(g, model, config) if dataset == "locomo" else long_replay(g))
            if dataset == "locomo" or i % 100 == 0:
                print(dataset, i, len(rows), flush=True)
        save_rows(out / f"{dataset}_predictions.jsonl", rows)
        metrics = report(rows, folder / dataset / "labels.private.jsonl")
        save_rows(out / f"{dataset}.jsonl", rows)
        save(out / f"{dataset}.json", metrics)
        print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=V6)
    parser.add_argument("--index", type=Path, default=HERE / "index")
    args = parser.parse_args()
    main(args.folder, args.index, args.out)
