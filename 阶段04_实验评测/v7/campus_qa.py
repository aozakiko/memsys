"""Generate short answers from the original event texts referenced by retrieval."""
from collections import Counter
from pathlib import Path
import argparse
import unicodedata

from campus_bench import V6
from index_bench import read_json, read_rows, save, save_rows, sha
from memory_system.generation import TransformersGenerator

PROMPT = ("请只依据资料回答。只输出简短答案（课程完整名称、YYYY-MM-DD日期、教室编号或座位位置），"
          "不要解释或重复问题。资料不足时只输出：未知。")
LIMIT = 24


def normalized(text):
    return unicodedata.normalize("NFKC", text).strip().rstrip("。.")


def questions(folder, inputs):
    for group in read_rows(folder / "campus/input.jsonl"):
        if group["split"] != "test":
            continue
        for q in group["questions"]:
            visible = {e["id"]: e for e in group["events"][:q["after"]] if e["session"] == q["session"]}
            for variant, predictions in inputs.items():
                chosen = predictions[q["id"]]
                evidence = "\n".join(visible[key]["text"] for key in sorted(chosen))
                messages = [dict(role="system", content=PROMPT),
                            dict(role="user", content=f"资料：{evidence}\n问题：{q['text']}")]
                yield dict(id=q["id"], variant=variant, chosen=chosen, messages=messages)


def main(args):
    out = args.out
    out.mkdir(parents=True)
    files = {"original": args.campus / "predictions.jsonl", "regression": args.regression / "test.jsonl"}
    manifest = read_json(args.folder / "manifest.json")
    for name in ("campus/input.jsonl", "campus/labels.private.jsonl"):
        if sha(args.folder / name) != manifest["files"][name]:
            raise ValueError(name)
    inputs = {k: {row["id"]: row["selected"] for row in read_rows(file) if row["variant"] == "full"}
              for k, file in files.items()}
    model = TransformersGenerator(args.model)
    save(out / "protocol.json", dict(model=model.name, sha=sha(args.model / "model.safetensors"),
         script=sha(Path(__file__)), prompt=PROMPT, batch=8, max_tokens=LIMIT, sample=False,
         inputs={name:sha(file) for name, file in files.items()}))
    tok = model.tokenizer
    tok.padding_side = "left"
    rows = list(questions(args.folder, inputs))
    prompts = list(dict.fromkeys(model._prompt(r["messages"]) for r in rows))
    outputs = {}
    for offset in range(0, len(prompts), 8):
        batch = prompts[offset:offset+8]
        encoded = tok(batch, padding=True, add_special_tokens=False, return_tensors="pt")
        length = encoded.input_ids.shape[1]
        if length + LIMIT > model.max_context_tokens:
            raise ValueError("Context budget")
        with model._torch.inference_mode():
            generated = model.model.generate(**encoded, max_new_tokens=LIMIT, do_sample=False,
                                             pad_token_id=tok.pad_token_id)
        for prompt, text in zip(batch, tok.batch_decode(generated[:, length:], skip_special_tokens=True)):
            outputs[prompt] = text
        if offset % 40 == 0:
            print(len(outputs), len(prompts), flush=True)
    for r in rows:
        r["generated"] = outputs[model._prompt(r["messages"])]
    save_rows(out / "answers.jsonl", rows)
    labels = {r["id"]: r for r in read_rows(args.folder / "campus/labels.private.jsonl")}
    counts, correct = Counter(), Counter()
    for r in rows:
        gold = labels[r["id"]]
        r["gold"] = gold["answer"] if not gold["abstain"] else "未知"
        r["em"] = normalized(r["gold"]) == normalized(r["generated"])
        for tag in ("all", gold["category"], "negative" if gold["abstain"] else "answerable"):
            key = r["variant"] + "/" + tag
            counts[key] += 1
            correct[key] += r["em"]
    save_rows(out / "scored.jsonl", rows)
    summary = {k:[correct[k], n] for k, n in counts.items()}
    save(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=V6)
    for name in ("campus", "regression", "model"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
