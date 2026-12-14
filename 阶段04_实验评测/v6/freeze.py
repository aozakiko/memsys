"""Build or check the week 11 replay files without touching earlier releases."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks import LONG_SHA, LOCO_SHA, long_group, loco_group
from campus import groups

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RELEASE_SHA = "c2f16b47c4654da7e888d0656b269b33e88088881080723a0a54a4198880be6b"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_source(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Source digest mismatch: {path.name}")
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def dump(stream, item):
    stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def replay(group, q, full_history=False):
    """Return only the dialogue visible to the current question."""
    if full_history and "at" not in q:
        raise ValueError("Full-history comparison requires a dated question")
    stop = len(group["events"]) if full_history else q["after"]
    for event in group["events"][:stop]:
        if "family" not in group or event["session"] == q["session"]:
            yield event


def validate(group, labels):
    events = group["events"]
    ids = {e["id"] for e in events}
    if len(ids) != len(events) or not events:
        raise ValueError("Empty history or duplicate event")
    if any(set(e) != {"id", "session", "at", "text"} for e in events):
        raise ValueError("Unexpected field in input")
    times = [datetime.fromisoformat(e["at"]) for e in events]
    if times != sorted(times):
        raise ValueError("History order")
    for q, label in zip(group["questions"], labels, strict=True):
        if q["id"] != label["id"] or set(q) - {"id", "session", "text", "after", "at"}:
            raise ValueError("Question/label schema")
        if not 0 <= q["after"] <= len(events):
            raise ValueError("Invalid replay cutoff")
        if "at" in q and q["after"] != sum(t <= datetime.fromisoformat(q["at"]) for t in times):
            raise ValueError("Question cutoff inconsistent with source dates")
        required = set(label["evidence"])
        excluded = set(label.get("forbidden", []))
        if not (required | excluded) <= ids or required & excluded:
            raise ValueError("Missing or contradictory references")
        if "family" in group:
            visible = {e["id"]: e for e in replay(group, q)}
            if not required <= visible.keys() or label["abstain"] != (not required):
                raise ValueError("Inaccessible campus evidence")
            if required and not any(label["answer"] in visible[k]["text"] for k in required):
                raise ValueError("Unsupported campus answer")


def write_set(root, name, pairs):
    folder = root / name
    folder.mkdir()
    counts, categories = Counter(), Counter()
    seen, families, users = set(), {}, {}
    with (folder/"input.jsonl").open("w", encoding="utf8", newline="\n") as public, \
         (folder/"labels.private.jsonl").open("w", encoding="utf8", newline="\n") as gold, \
         (folder/"review.jsonl").open("w", encoding="utf8", newline="\n") as review:
        for group, labels in pairs:
            validate(group, labels)
            split = group["split"]
            if users.setdefault(group["user"], split) != split:
                raise ValueError("User split across datasets")
            if "family" in group and families.setdefault(group["family"], split) != split:
                raise ValueError("Wording family split across datasets")
            counts["groups"] += 1
            counts["events"] += len(group["events"])
            counts["sessions"] += len({e["session"] for e in group["events"]})
            counts[split + "_groups"] += 1
            dump(public, group)
            for q, label in zip(group["questions"], labels, strict=True):
                if q["id"] in seen:
                    raise ValueError("Duplicate question")
                seen.add(q["id"])
                counts["questions"] += 1
                counts[split + "_questions"] += 1
                counts["abstain"] += label["abstain"]
                categories[str(label["category"])] += 1
                reasons = []
                if name == "longmemeval":
                    future = group["events"][q["after"]:]
                    late = sorted(set(label["evidence"]) & {e["id"] for e in future})
                    label["late_support"] = late
                    counts["questions_with_future_history"] += bool(future)
                    counts["future_sessions"] += len(future)
                    counts["questions_with_late_support"] += bool(late)
                    counts["late_support_sessions"] += len(late)
                    counts["questions_with_repeated_ids"] += bool(label["repeated_session_ids"])
                    if late:
                        reasons.append("late_support")
                if name == "locomo":
                    if label["unresolved"]:
                        reasons.append("unresolved_reference")
                    if not label["raw_evidence"]:
                        reasons.append("missing_reference")
                    if label["raw_evidence"] != label["evidence"] and not label["unresolved"]:
                        counts["normalized_references"] += 1
                if reasons:
                    counts.update(reasons)
                    dump(review, dict(id=q["id"], reasons=reasons, raw=label.get("raw_evidence"),
                                      unresolved=label.get("unresolved"), late=label.get("late_support")))
                dump(gold, label)
    return dict(counts=counts, categories=categories)


def build(root, long_source, loco_source):
    datasets = {"campus": write_set(root, "campus", groups())}
    if long_source:
        datasets["longmemeval"] = write_set(root, "longmemeval",
            map(long_group, read_source(long_source, LONG_SHA)))
        datasets["longmemeval"].update(sha256=LONG_SHA, revision="98d7416c24c778c2fee6e6f3006e7a073259d48f")
    if loco_source:
        datasets["locomo"] = write_set(root, "locomo", map(loco_group, read_source(loco_source, LOCO_SHA)))
        datasets["locomo"].update(sha256=LOCO_SHA, revision="3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376")
    manifest = dict(protocol="replay-v6", datasets=datasets,
                    files={p.relative_to(root).as_posix():sha(p) for p in sorted(root.glob("*/*.jsonl"))})
    with (root/"manifest.json").open("w", encoding="utf8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
    return manifest


def verify(root):
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf8"))
    if set(manifest["datasets"]) == {"campus","longmemeval","locomo"} and sha(root/"manifest.json") != RELEASE_SHA:
        raise ValueError("Release manifest differs from the pinned version")
    actual = {p.relative_to(root).as_posix():sha(p) for p in sorted(root.glob("*/*.jsonl"))}
    if not actual or actual != manifest["files"]:
        raise ValueError("Frozen file digest mismatch")
    for name, dataset in manifest["datasets"].items():
        folder = root / name
        gold = iter(lines(folder/"labels.private.jsonl"))
        count = 0
        for group in lines(folder/"input.jsonl"):
            labels = [next(gold) for q in group["questions"]]
            validate(group, labels)
            count += len(labels)
        if next(gold, None) is not None or count != dataset["counts"]["questions"]:
            raise ValueError(f"Label count mismatch: {name}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "verify"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--campus-only", action="store_true")
    parser.add_argument("--long-source", type=Path, default=BASE/"v2/public_sources/longmemeval-cleaned/longmemeval_s_cleaned.json")
    parser.add_argument("--loco-source", type=Path, default=BASE/"v6_sources/locomo-source/data/locomo10.json")
    args = parser.parse_args()
    if args.action == "build":
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            staging = Path(temp)/"data"
            staging.mkdir()
            build(staging, None if args.campus_only else args.long_source,
                  None if args.campus_only else args.loco_source)
            result = verify(staging)
            staging.rename(args.output)
    else:
        result = verify(args.output)
    print(json.dumps(result["datasets"], ensure_ascii=False, indent=2))
    print("manifest sha256:", sha(args.output/"manifest.json"))
