"""Post-test regression, kept separate from original blind predictions."""
import argparse
from pathlib import Path
from campus_bench import (V6, MODEL, StudyExtractor, TransformersEmbedding, faiss, read_json,
                          replay, save, save_rows, score, sha, source_hashes)


def main(folder, campus, out):
    protocol = read_json(campus / "protocol.json")
    frozen = read_json(campus / "frozen.json")
    if protocol["data"] != sha(folder / "manifest.json") or frozen["dev_sha"] != sha(campus / "dev.json"):
        raise ValueError("Protocol mismatch")
    meta = read_json(folder / "manifest.json")
    for name in ("campus/input.jsonl", "campus/labels.private.jsonl"):
        if sha(folder / name) != meta["files"][name]:
            raise ValueError(name)
    m, build, search = protocol["index"]["config"]
    hnsw = dict(ann_backend="hnsw", hnsw_m=m, ef_construction=build, ef_search=search)
    out.mkdir(parents=True)
    save(out / "protocol.json", dict(stage="post-test regression", original=sha(campus / "frozen.json"),
         script=sha(Path(__file__)), source=source_hashes(), extractor=StudyExtractor.name))
    model = TransformersEmbedding(MODEL)
    faiss.omp_set_num_threads(1)
    for split in ("dev", "test"):
        rows = list(replay(folder, split, model, hnsw, {"full": frozen["variants"]["full"]}, StudyExtractor))
        summary = score(folder, rows)["full"]
        updates = [r for r in rows if r["category"] == "update"]
        summary["updated"] = sum(any(action == "updated" and source in r["required"]
                                     for source, action, _ in r["actions"]) for r in updates)
        summary["updates"] = len(updates)
        save_rows(out / f"{split}.jsonl", rows)
        save(out / f"{split}.json", summary)
        print(split, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=V6)
    parser.add_argument("--campus", type=Path, required=True)
    args = parser.parse_args()
    main(args.folder, args.campus, args.out)
