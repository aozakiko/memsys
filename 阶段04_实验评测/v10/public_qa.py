"""Paired downstream QA on frozen V7 retrieval outputs."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import re
import statistics
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "阶段03_系统实现"))
from memory_system.generation import TransformersGenerator

ROUTES = {"locomo": "hybrid", "longmemeval": "cutoff"}
PROMPT = ("Answer the question briefly using the conversation notes. "
          "Give just the answer. If unknown, say unknown.")
LIMIT = 24


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def tokens(s):
    return [w for w in re.findall(r"\w+", unicodedata.normalize("NFKC", str(s)).casefold())
            if w not in {"a", "an", "the"}]


def excerpt(event, question, tok):
    ids = tok.encode(event["text"], add_special_tokens=False)
    terms = set(tokens(question))
    windows = [tok.decode(ids[i:i+96]) for i in range(0, max(1, len(ids)-32), 64)]
    text = max(windows, key=lambda s: len(terms.intersection(tokens(s))))
    return f'{str(event["at"])[:10]}: {text}', len(ids) > 96


def prepare(dataset, model, size, protocol):
    folder = ROOT / "v6/frozen"
    manifest = json.loads((folder/"manifest.json").read_text("utf8"))
    source = folder / dataset / "input.jsonl"
    predictions = ROOT / "v7/public" / (dataset+".jsonl")
    if sha(source) != manifest["files"][dataset+"/input.jsonl"]:
        raise ValueError(dataset)
    candidates = {r["id"]: (r["after"], r["selected"]) for r in rows(predictions)
                  if r["variant"] == ROUTES[dataset] and r["kind"] == "answerable"}
    sample = sorted(candidates, key=lambda k: hashlib.sha256(f"v10:{dataset}:{k}".encode()).digest())[:size]
    protocol[dataset] = dict(route=ROUTES[dataset], pop=len(candidates), sample=sample,
                             source=sha(source), predictions=sha(predictions))
    found = set()
    for group in rows(source):
        for q in group["questions"]:
            key = q["id"]
            if key not in sample:
                continue
            cutoff, selected = candidates[key]
            visible = {e["id"]:e for e in group["events"][:q["after"]]}
            if key in found or len(visible) != q["after"] or cutoff != q["after"]:
                raise ValueError(key)
            found.add(key)
            notes = [excerpt(visible[k], q["text"], model.tokenizer) for k in selected]
            for condition in ("empty", "retrieved"):
                evidence = "\n".join(n[0] for n in notes) if condition == "retrieved" else ""
                question = f"Notes:\n{evidence}\nQuestion: {q['text']}"
                prompt = model._prompt([dict(role="system",content=PROMPT),dict(role="user",content=question)])
                yield dict(dataset=dataset, id=key, condition=condition, prompt=prompt,
                           selected=selected if evidence else [], clipped=sum(n[1] for n in notes) if evidence else 0,
                           length=len(model.tokenizer.encode(prompt, add_special_tokens=False)))
    if len(found) != size:
        raise ValueError("Incomplete sample")


def score(out, items):
    summary = {}
    folder = ROOT / "v6/frozen"
    files = json.loads((folder/"manifest.json").read_text("utf8"))["files"]
    for dataset in ROUTES:
        name = dataset+"/labels.private.jsonl"
        if sha(folder/name) != files[name]:
            raise ValueError(name)
        labels = {r["id"]: r for r in rows(folder/name)}
        part = [r for r in items if r["dataset"] == dataset]
        for r in part:
            gold = labels[r["id"]]
            ref, pred = tokens(gold["answer"]), tokens(r["generated"])
            overlap = sum((Counter(ref) & Counter(pred)).values())
            r.update(em=bool(ref) and ref == pred, f1=2*overlap/max(1, len(ref)+len(pred)),
                     complete=set(gold["evidence"]) <= set(r["selected"]))
        for group in ("empty", "retrieved", "complete", "incomplete"):
            sub = [r for r in part if r["condition"] == group or
                   (group in {"complete", "incomplete"} and r["condition"] == "retrieved"
                    and r["complete"] == (group == "complete"))]
            summary[dataset+"/"+group] = dict(n=len(sub), em=sum(r["em"] for r in sub),
                    f1=statistics.mean(r["f1"] for r in sub) if sub else None,
                    clipped=sum(bool(r["clipped"]) for r in sub))
    save(out/"scores.json", items)
    save(out/"summary.json", summary)
    print(summary)


def main(args):
    model = TransformersGenerator(args.model)
    tok = model.tokenizer
    tok.padding_side = "left"
    protocol = dict(prompt=PROMPT, model=model.name, weights=sha(args.model/"model.safetensors"),
                    script=sha(Path(__file__)), batch=8, limit=LIMIT, greedy=True)
    items = [r for dataset in ROUTES for r in prepare(dataset, model, args.n, protocol)]
    args.out.mkdir(parents=True)
    save(args.out/"protocol.json", protocol)
    items.sort(key=lambda r:r["length"])
    for offset in range(0, len(items), 8):
        part = items[offset:offset+8]
        packed = tok([r["prompt"] for r in part], padding=True, add_special_tokens=False, return_tensors="pt")
        width = packed.input_ids.shape[1]
        if width + LIMIT > model.max_context_tokens:
            raise ValueError("Prompt too long")
        with model._torch.inference_mode():
            result = model.model.generate(**packed, do_sample=False, max_new_tokens=LIMIT, pad_token_id=tok.pad_token_id)
        for r, answer in zip(part, tok.batch_decode(result[:,width:], skip_special_tokens=True)):
            r["generated"] = answer.strip()
        print(offset+len(part), len(items), flush=True)
    save(args.out/"answers.json", items)
    score(args.out, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--n", type=int, default=32)
    main(parser.parse_args())
