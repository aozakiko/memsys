"""Cross-check raw files and create a compact figure and digest ledger."""
from pathlib import Path
import argparse
import json
import math
import hashlib
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8") as handle:
        return [json.loads(line) for line in handle]


def check(base):
    def require(condition, context):
        if not condition:
            raise ValueError(context)
    index = base / "index"
    for name in ("dev", "test", "scale_1000", "scale_10000", "scale_100000"):
        raw = rows(index / f"{name}.jsonl")
        for summary in read(index / f"{name}.json"):
            data = [r for r in raw if r["config"] == summary["config"]]
            require(len({(r["query"], r["repeat"]) for r in data}) == len(data) == 3*summary["queries"], name)
            require(math.isclose(mean(len(set(r["ann"]) & set(r["exact"]))/10 for r in data),
                                 summary["recall"]), name)
    for stage in ("campus", "regression"):
        test = rows(base / stage / "test.jsonl")
        scores = read(base / stage / "test.json")
        for key in {r["variant"] for r in test}:
            part = [r for r in test if r["variant"] == key]
            summary = scores[key] if stage == "campus" else scores
            require(len({r["id"] for r in part}) == len(part) == 192, key)
            require(all(r["bytes"] <= 6000 for r in part), key)
            require(sum(bool(r["required"]) and set(r["required"]) <= set(r["selected"])
                        and not r["excluded"] for r in part) == summary["clean"], key)
    for dataset, n in (("locomo", 1986), ("longmemeval", 500)):
        summary = read(base / "public" / f"{dataset}.json")
        data = rows(base / "public" / f"{dataset}.jsonl")
        for key, result in summary.items():
            part = [r for r in data if r["variant"] == key]
            require(len({r["id"] for r in part}) == len(part) == n, key)
            valid = [r for r in part if r["kind"] == "answerable"]
            require(len(valid) == result["answerable"]["n"] and
                    sum(set(r["required"]) <= set(r["selected"]) for r in valid)
                    == result["answerable"]["complete"], key)
    forget = rows(base / "forget/runs.jsonl")
    require(len(forget) == 48 and len({r["before"]["total"] for r in forget if r["group"] == 0}) == 1,
            "forget controls")
    for group in range(8):
        part = [r for r in forget if r["group"] == group]
        require(len({r["policy"] for r in part}) == 6 and len({r["before"]["total"] for r in part}) == 1,
                "unmatched policy groups")
    require(len(rows(base / "weights/probe.jsonl")) == 336, "weights")
    qa = rows(base / "qa/scored.jsonl")
    results = read(base / "qa/summary.json")
    for variant in ("original", "regression"):
        part = [r for r in qa if r["variant"] == variant]
        require(len({r["id"] for r in part}) == len(part) == 192 and
                [sum(r["em"] for r in part), len(part)] == results[variant+"/all"], variant)
    return results


def figure(base, results):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    tags = ["coreference", "before_update", "update", "history", "interference", "private_read"]
    for offset, variant, label, color in [(-.18, "original", "首次测试", "#43597A"),
                                          (.18, "regression", "修复后回归", "#008573")]:
        heights = [results[f"{variant}/{tag}"][0] for tag in tags]
        bars = a.bar([i+offset for i in range(6)], heights, width=.35, label=label, color=color)
        a.bar_label(bars, padding=2)
    a.set_xticks(range(6), ["指代","更新前","改期","历史","干扰","私有"])
    a.set_ylim(0, 31)
    a.set_title("校园短答案精确匹配（每类 24 题）")
    a.legend(loc="upper left", ncol=2, frameon=False)
    stats = read(base / "forget/summary.json")
    keys = ["none","time","capacity_k1","capacity_k2","conflict","combined"]
    vals = [stats[k]["after"]/1024 for k in keys]
    bars = b.barh(range(6), vals, color=["#43597A"] + ["#008573"]*5)
    b.bar_label(bars, fmt="%.1f", padding=3)
    b.set_yticks(range(6), ["保留","时间","容量 K=1","容量 K=2","冲突","组合"])
    b.invert_yaxis()
    b.set_xlim(0, 350)
    b.set_title("检查点与归档文件合计（KiB）")
    for axis in (a,b):
        axis.spines[["right","top"]].set_visible(False)
    fig.savefig(base / "实验对照.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    result = check(args.root)
    if args.plot:
        figure(args.root, result)
    ledger = {p.relative_to(args.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(args.root.glob("*/*.json*"))}
    print(json.dumps(ledger, ensure_ascii=False, indent=2))
