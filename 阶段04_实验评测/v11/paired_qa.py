"""Same questions, fixed model. Support IDs are used only for the annotation arm."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"v10"))
from public_qa import (TransformersGenerator, ROUTES, LIMIT, PROMPT, excerpt,
                       rows, save, score, sha)

SHORT = ("Extract the shortest answer from the notes. Output a name, number, date, "
         "or short phrase only. For a list, separate items with commas. "
         "Use the latest applicable update. If unknown, say unknown.")


def load(path):
    return json.loads(path.read_text("utf8"))


def prepare(model, protocol):
    source = ROOT/"v6/frozen"
    manifest = load(source/"manifest.json")["files"]
    for dataset in ROUTES:
        for part in ("input.jsonl", "labels.private.jsonl"):
            name = dataset+"/"+part
            if sha(source/name) != manifest[name]:
                raise ValueError(name)
        sample = set(protocol[dataset]["sample"])
        keys = {r["id"]: r["selected"] for r in rows(ROOT/"v7/public"/(dataset+".jsonl"))
                if r["variant"] == ROUTES[dataset] and r["id"] in sample}
        supports = {r["id"]: r["evidence"] for r in rows(source/dataset/"labels.private.jsonl")
                    if r["id"] in sample}
        for group in rows(source/dataset/"input.jsonl"):
            for q in group["questions"]:
                key = q["id"]
                if key not in sample:
                    continue
                visible = {e["id"]:e for e in group["events"][:q["after"]]}
                available = [k for k in supports[key] if k in visible]
                for condition, prompt, selected in (("short",SHORT,keys[key]),
                                                    ("support",PROMPT,available)):
                    notes = [excerpt(visible[k], q["text"], model.tokenizer) for k in selected]
                    evidence = "\n".join(n[0] for n in notes)
                    question = f"Notes:\n{evidence}\nQuestion: {q['text']}"
                    content = model._prompt([dict(role="system",content=prompt),
                                             dict(role="user",content=question)])
                    yield dict(dataset=dataset, id=key, condition=condition, prompt=content,
                               missing=len(supports[key])-len(available),
                               selected=selected, clipped=sum(n[1] for n in notes),
                               length=len(model.tokenizer.encode(content, add_special_tokens=False)))


def run(out, path):
    ref = ROOT/"v10/qa"
    protocol = load(ref/"protocol.json")
    model = TransformersGenerator(path)
    assert model.name == protocol["model"] and sha(path/"model.safetensors") == protocol["weights"]
    assert LIMIT == protocol["limit"] and PROMPT == protocol["prompt"]
    baseline = [r for r in load(ref/"answers.json") if r["condition"] == "retrieved"]
    original = {(r["dataset"], r["id"]):r for r in baseline}
    items = list(prepare(model, protocol))
    assert len(items) == 2*len(original) == 128
    for row in items:
        if row["condition"] == "short":
            refrow = original[row["dataset"], row["id"]]
            assert row["prompt"] == refrow["prompt"].replace(PROMPT, SHORT, 1)
    out.mkdir(parents=True)
    save(out/"protocol.json", dict(original=protocol, answers=sha(ref/"answers.json"),
         short=SHORT, script=sha(Path(__file__)), helper=sha(ROOT/"v10/public_qa.py")))
    tok = model.tokenizer
    tok.padding_side = "left"
    items.sort(key=lambda r:r["length"])
    for offset in range(0, len(items), 8):
        part = items[offset:offset+8]
        batch = tok([r["prompt"] for r in part], padding=True, add_special_tokens=False, return_tensors="pt")
        width = batch.input_ids.shape[1]
        assert width + LIMIT <= model.max_context_tokens
        with model._torch.inference_mode():
            result = model.model.generate(**batch, do_sample=False, max_new_tokens=LIMIT,
                                          pad_token_id=tok.pad_token_id)
        for r, answer in zip(part, tok.batch_decode(result[:,width:], skip_special_tokens=True)):
            r["generated"] = answer.strip()
        print(offset+len(part), len(items), flush=True)
    save(out/"answers.json", items+baseline)
    score(out, items+baseline)
    summarize(out)


def summarize(out):
    items = load(out/"scores.json")
    result = {}
    for dataset in ROUTES:
        by_key = {(r["condition"], r["id"]): r for r in items if r["dataset"] == dataset}
        base = [r for (c,_),r in by_key.items() if c == "retrieved"]
        assert len(base)==32 and len(by_key)==96
        for c in ("retrieved", "short", "support"):
            pairs = [(r, by_key[c,r["id"]]) for r in base]
            for suffix, group in [("",pairs),("/visible",[(x,y) for x,y in pairs
                                        if not by_key["support",x["id"]]["missing"]])]:
                result[dataset+"/"+c+suffix] = dict(n=len(group), em=sum(y["em"] for x,y in group),
                      f1=sum(y["f1"] for x,y in group)/len(group),
                      gains=sum(y["em"] and not x["em"] for x,y in group),
                      losses=sum(x["em"] and not y["em"] for x,y in group),
                      clipped=sum(bool(y["clipped"]) for x,y in group))
    save(out/"summary.json",result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,required=True)
    args = parser.parse_args()
    run(args.out,args.model)
