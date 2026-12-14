from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze import build, verify, validate, replay
from benchmarks import long_group, resolve_refs
from campus import groups


def test_replay_private_turn_and_late_evidence():
    group, labels = next(groups())
    validate(group, labels)
    private = group["events"][-1]
    assert private not in list(replay(group, group["questions"][-2]))
    assert list(replay(group, group["questions"][-1])) == [private]
    corrupted = deepcopy(labels)
    corrupted[1]["evidence"] = labels[3]["evidence"]
    with pytest.raises(ValueError, match="Inaccessible"):
        validate(group, corrupted)


def test_cutoff_redaction_and_repeated_ids():
    times = [f"2026/01/0{d} (Thu) 12:00" for d in (3, 1, 2)]
    sample = dict(question_id="sample_abs", question_type="synthetic", question="Which?",
                  question_date=times[2], answer="Private label", answer_session_ids=["support"],
                  haystack_dates=times, haystack_session_ids=["support", "repeat", "repeat"],
                  haystack_sessions=[[dict(role="user", content=word, has_answer=True)]
                                     for word in ("late", "early", "equal")])
    group, labels = long_group(sample)
    validate(group, labels)
    q, = group["questions"]
    assert labels[0]["abstain"] and labels[0]["evidence"]
    assert [e["text"] for e in replay(group, q)] == ["user: early", "user: equal"]
    assert len(list(replay(group, q, full_history=True))) == 3
    assert all(value not in str(group) for value in ("sample_abs", "Private label", "has_answer", "support"))
    sample["answer_session_ids"] = ["repeat"]
    with pytest.raises(ValueError, match="Unresolved"):
        long_group(sample)


def test_split_references_without_guessing_unknown_turns():
    assert resolve_refs(["D1:02; D:2:3", "D2:3", "D", "D3:1"], {"D1:2", "D2:3"}) == (
        ["D1:2", "D2:3"], ["D", "D3:1"])


def test_manifest_detects_modified_label(tmp_path):
    build(tmp_path, None, None)
    verify(tmp_path)
    with (tmp_path/"campus/labels.private.jsonl").open("a", encoding="utf8") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify(tmp_path)
