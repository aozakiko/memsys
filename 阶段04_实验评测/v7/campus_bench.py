"""Natural-language replay. Freeze query parameters on development users only."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import json

from index_bench import (HERE, MODEL, TransformersEmbedding, faiss, np, read_json,
                         read_rows, save, save_rows, sha, source_hashes)
from run_retrieval_v4 import trial_uuids
from memory_system import MemoryStore
from memory_system.course import CourseExtractor, StudyExtractor, history_at

V6 = HERE.parent / "v6/frozen"
GRID = {f"k{k}_g{gate}": dict(top_k=k, min_evidence=gate, route_weight=.35)
        for k in (2, 3, 4, 6) for gate in (None, .5, .6, .7)}
ABLATIONS = {"full": {}, "no_vector_route": {"enable_semantic": False},
             "no_bm25": {"enable_lexical": False}, "no_graph": {"enable_structure": False},
             "no_mmr": {"enable_mmr": False}, "no_history": {"historical": False},
             "no_gate": {"min_evidence": None}, "no_blend": {"route_weight": 0}}
WEIGHTS = {"semantic": [.85,.05,.05,.05], "importance": [.35,.45,.1,.1],
           "recency": [.35,.1,.45,.1], "frequency": [.35,.1,.1,.45], "equal": [.25]*4}
BUDGET = 6000


def replay(folder, split, model, hnsw, variants, course=CourseExtractor):
    for group in read_rows(folder / "campus/input.jsonl"):
        if group["split"] != split:
            continue
        user = group["user"]
        with (TemporaryDirectory() as tmp, patch("memory_system.store.uuid", trial_uuids()),
              MemoryStore(tmp, embedder=model, extractor=course() if course else None,
                          **hnsw) as store):
            ids, pos, actions = defaultdict(set), 0, []
            for q in group["questions"]:
                if q["after"] < pos:
                    raise ValueError("Replay moved backwards")
                while pos < q["after"]:
                    e = group["events"][pos]
                    obj = store.ingest(user, e["session"], e["text"], now=e["at"])
                    for r in obj["results"]:
                        ids[r["id"]].add(e["id"])
                        actions.append((e["id"], r["action"], r["memory"]["predicate"]))
                    pos += 1
                now = group["events"][pos-1]["at"]
                visible = {e["id"] for e in group["events"][:pos] if e["session"] == q["session"]}
                for i, (name, variant) in enumerate(variants.items()):
                    options = variant.copy()
                    as_of = history_at(q["text"], now) if options.pop("historical", course) else now
                    r = store.query(user, q["session"], q["text"], now=now, as_of=as_of,
                                    token_budget=BUDGET, record_access=False, **options)
                    chosen = [sorted(ids[m["id"]]) for m in r["memories"]]
                    selected = {x for group_ids in chosen for x in group_ids}
                    if not selected <= visible or r["used_tokens"] > BUDGET:
                        raise ValueError("Visibility or budget violation")
                    yield dict(id=q["id"], variant=name, after=pos, selected=sorted(selected),
                               ranked=chosen, seq=r["snapshot_seq"], as_of=as_of, actions=actions.copy(),
                               ann=r["ann"], ms=r["latency_ms"], first=i == 0,
                               components=[m["score_components"] for m in r["memories"]],
                               bytes=r["used_tokens"])


def score(folder, rows):
    # Label order follows dev then test; decode only the requested split.
    wanted = {r["id"] for r in rows}
    labels = {}
    with (folder / "campus/labels.private.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            if labels.keys() == wanted:
                break
            label = json.loads(line)
            if label["id"] in wanted:
                labels[label["id"]] = label
    groups = defaultdict(list)
    for r in rows:
        gold = labels[r["id"]]
        need, seen = set(gold["evidence"]), set(r["selected"])
        bad = sorted(seen.intersection(gold["forbidden"]))
        r.update(category=gold["category"], required=sorted(need), excluded=bad,
                 complete=bool(need) and need <= seen, clean=bool(need) and need <= seen and not bad,
                 recall=len(need & seen)/len(need) if need else None)
        groups[r["variant"]].append(r)
    summaries = {}
    for name, part in groups.items():
        if len(part) != len(wanted) or {r["id"] for r in part} != wanted:
            raise ValueError("Unpaired results")
        valid = [r for r in part if r["required"]]
        times = [r["ms"] for r in part]
        summaries[name] = dict(n=len(part), answerable=len(valid),
            complete=sum(r["complete"] for r in valid), clean=sum(r["clean"] for r in valid),
            recall=float(np.mean([r["recall"] for r in valid])),
            excluded=sum(bool(r["excluded"]) for r in part),
            abstained=sum(not r["required"] and not r["selected"] for r in part),
            mean_bytes=float(np.mean([r["bytes"] for r in part])),
            mean_ms=float(np.mean(times)), p99=float(np.percentile(times, 99)))
    return summaries


def main(folder, index, out):
    manifest = read_json(folder / "manifest.json")
    for name in ("campus/input.jsonl", "campus/labels.private.jsonl"):
        if sha(folder / name) != manifest["files"][name]:
            raise ValueError(name)
    selected = read_json(index / "selected.json")
    if selected["dev_sha"] != sha(index / "dev.json"):
        raise ValueError("Index development run changed")
    m, build, search = selected["config"]
    hnsw = dict(ann_backend="hnsw", hnsw_m=m, ef_construction=build, ef_search=search)
    out.mkdir(parents=True)
    save(out / "protocol.json", dict(grid=GRID, ablations=ABLATIONS, weights=WEIGHTS,
         index=selected, budget=BUDGET, script=sha(Path(__file__)), source=source_hashes(),
         data=sha(folder / "manifest.json"), priority=["clean", "abstained", "complete", "-bytes"]))
    model = TransformersEmbedding(MODEL)
    faiss.omp_set_num_threads(1)
    if selected["model"] != model.name:
        raise ValueError("Embedding version changed")
    dev = list(replay(folder, "dev", model, hnsw, GRID))
    scores = score(folder, dev)
    save_rows(out / "dev.jsonl", dev)
    save(out / "dev.json", scores)
    choice = max(GRID, key=lambda n: (scores[n]["clean"], scores[n]["abstained"],
                                      scores[n]["complete"], -scores[n]["mean_bytes"]))
    variants = {name: {**GRID[choice], **v} for name, v in ABLATIONS.items()}
    variants.update({name: dict(GRID[choice], weights=w) for name, w in WEIGHTS.items()})
    save(out / "frozen.json", dict(choice=choice, variants=variants, dev_sha=sha(out / "dev.json")))
    print(choice, scores[choice], flush=True)
    test = list(replay(folder, "test", model, hnsw, variants))
    test += list(replay(folder, "test", model, hnsw, {"generic": GRID[choice]}, course=None))
    test += list(replay(folder, "test", model, {}, {"lsh": GRID[choice]}))
    save_rows(out / "predictions.jsonl", test)
    scores = score(folder, test)
    save_rows(out / "test.jsonl", test)
    save(out / "test.json", scores)
    print(scores["full"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=V6)
    parser.add_argument("--index", type=Path, default=HERE / "index")
    args = parser.parse_args()
    main(args.folder, args.index, args.out)
