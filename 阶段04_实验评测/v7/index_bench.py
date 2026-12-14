"""Frozen exact-neighbour reference, graph selection and independent scaling run."""
import argparse
from itertools import product
from pathlib import Path
import platform
import sys
import time

import faiss
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v4"))
from run_retrieval_v4 import (APP, data_manifest, read_rows, read_json, save, save_rows,
                              sha, software_environment, source_hashes)
from memory_system.vector import TransformersEmbedding

MODEL = APP / "models/bge-small-zh-v1.5"
DATA = HERE.parent / "v2/data"
GRID = list(product((8, 16), (40, 100), (16, 64)))
K = 10


def measure(out, name, data, queries, configs):
    exact = faiss.IndexFlatIP(data.shape[1])
    exact.add(data)
    rows, summaries = [], []
    for m, build in sorted(set(c[:2] for c in configs)):
        graph = faiss.IndexHNSWFlat(data.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        graph.hnsw.efConstruction = build
        start = time.perf_counter()
        graph.add(data)
        seconds = time.perf_counter() - start
        size = int(faiss.serialize_index(graph).nbytes)
        for config in configs:
            if config[:2] != (m, build):
                continue
            graph.hnsw.efSearch = config[2]
            for i in range(10):
                graph.search(queries[i:i+1], K)
            timings, recalls = [], []
            for i in range(len(queries)):
                query = queries[i:i+1]
                truth = exact.search(query, K)[1][0].tolist()
                for repeat in range(3):
                    start = time.perf_counter_ns()
                    found = graph.search(query, K)[1]
                    ms = (time.perf_counter_ns() - start) / 1e6
                    ids = found[0].tolist()
                    recall = len(set(ids) & set(truth)) / K
                    timings.append(ms)
                    recalls.append(recall)
                    rows.append(dict(query=i, config=config, repeat=repeat, exact=truth,
                                     ann=ids, recall=recall, ms=ms))
            summaries.append(dict(config=config, n=len(data), d=data.shape[1], queries=len(queries),
                                  bytes=size, build_s=seconds, recall=float(np.mean(recalls)),
                                  p50=float(np.median(timings)), p99=float(np.percentile(timings, 99))))
    save_rows(out / f"{name}.jsonl", rows)
    save(out / f"{name}.json", summaries)
    print(name, summaries, flush=True)
    return summaries


def campus(out, model, split, configs):
    # This benchmark pools vectors to measure neighbour fidelity only.
    texts = [e["content"] for g in read_rows(DATA / "events.jsonl") if g["split"] == split
             for e in g["events"] if e["write"]["shared"]]
    questions = [q["text"] for q in read_rows(DATA / "queries.public.jsonl") if q["split"] == split]
    docs = np.asarray(model.encode_many(texts), dtype="float32")
    queries = np.asarray(model.encode_many(questions, query=True), dtype="float32")
    faiss.omp_set_num_threads(1)
    return measure(out, split, docs, queries, configs)


def choose(results):
    eligible = [s for s in results if s["recall"] >= .95]
    if not eligible:
        eligible = [s for s in results if s["recall"] == max(x["recall"] for x in results)]
    return min(eligible, key=lambda x: (x["bytes"], x["p99"], x["config"]))["config"]


def main(out):
    out.mkdir(parents=True)
    save(out / "protocol.json", dict(grid=GRID, target=.95, k=K, repeats=3, seed=20261214,
         priority=["bytes", "p99", "config"], data=data_manifest(DATA), source=source_hashes(),
         software=software_environment(), cpu=platform.processor(), faiss=faiss.__version__,
         script=sha(Path(__file__)), model_files={f.name:sha(f) for f in MODEL.iterdir()
         if f.suffix in {".json", ".safetensors", ".txt"}}))
    model = TransformersEmbedding(MODEL)
    dev = campus(out, model, "dev", GRID)
    config = choose(dev)
    save(out / "selected.json", dict(config=config, model=model.name, dev_sha=sha(out / "dev.json")))
    campus(out, model, "test", [config])
    rng = np.random.default_rng(20261214)
    data = rng.standard_normal((100000, 512), dtype=np.float32)
    queries = rng.standard_normal((120, 512), dtype=np.float32)
    faiss.normalize_L2(data)
    faiss.normalize_L2(queries)
    for n in (1000, 10000, 100000):
        measure(out, f"scale_{n}", data[:n], queries, [config])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
