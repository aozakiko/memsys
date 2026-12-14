"""Adapters for pinned author releases. All scoring annotations live in labels."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import re

LONG_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
LOCO_SHA = "553cd5a15e25f2ceccc6ed185221eba645080c93e5b91087560a91aa5961f365"


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def iso(value, fmt):
    return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc).isoformat()


def long_group(item):
    qid = item["question_id"]
    gid = "l" + digest(qid)[:20]
    fmt = "%Y/%m/%d (%a) %H:%M"
    instant = iso(item["question_date"], fmt)
    ids = item["haystack_session_ids"]
    counts = Counter(ids)
    if any(counts[sid] != 1 for sid in item["answer_session_ids"]):
        raise ValueError(f"Unresolved supporting session: {qid}")
    events, support = [], []
    for index, (sid, day, turns) in enumerate(zip(ids, item["haystack_dates"],
                                                   item["haystack_sessions"], strict=True)):
        key = digest(f"{qid}|{index}|{sid}")[:20]
        if sid in item["answer_session_ids"]:
            support.append(key)
        body = "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)
        events.append(dict(id=key, session=key, at=iso(day, fmt), text=body))
    events.sort(key=lambda e: e["at"])
    after = sum(e["at"] <= instant for e in events)
    question = dict(id=gid, session="qa", text=item["question"], at=instant, after=after)
    label = dict(id=gid, original_id=qid, answer=item["answer"], evidence=support,
                 category=item["question_type"], abstain=qid.endswith("_abs"),
                 repeated_session_ids=len(ids)-len(counts))
    return dict(id=gid, user=gid, events=events, questions=[question], split="test"), [label]


def resolve_refs(values, known):
    """Normalize separator/zero-padding errors; leave ambiguous IDs for review."""
    good, bad = [], []
    for value in values:
        if not re.fullmatch(r"D:?\d+:\d+(?:[;\s]+D:?\d+:\d+)*", value.strip()):
            bad.append(value)
            continue
        for first, last in re.findall(r"D:?(\d+):(\d+)", value):
            key = f"D{int(first)}:{int(last)}"
            (good if key in known else bad).append(key)
    return list(dict.fromkeys(good)), bad


def loco_group(item):
    gid = str(item["sample_id"])
    conversation = item["conversation"]
    events, questions, labels = [], [], []
    keys = [k for k in conversation if re.fullmatch(r"session_\d+", k)]
    for key in sorted(keys, key=lambda k: int(k.split("_")[1])):
        at = iso(conversation[key + "_date_time"], "%I:%M %p on %d %B, %Y")
        for turn in conversation[key]:
            events.append(dict(id=turn["dia_id"], session=key, at=at,
                               text=f"{turn['speaker']}: {turn['text']}"))
    known = {e["id"] for e in events}
    for index, q in enumerate(item["qa"]):
        qid = f"{gid}-q{index:04d}"
        refs, bad = resolve_refs(q["evidence"], known)
        questions.append(dict(id=qid, session="qa", text=q["question"], after=len(events)))
        labels.append(dict(id=qid, category=q["category"], answer=q.get("answer"),
                           adversarial_answer=q.get("adversarial_answer"), raw_evidence=q["evidence"],
                           evidence=refs, unresolved=bad, abstain=q["category"] == 5))
    return dict(id=gid, user=gid, events=events, questions=questions, split="test"), labels
