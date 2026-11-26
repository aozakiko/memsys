from pathlib import Path
import json

import pytest

from run_retrieval_v4 import PROTOCOL, labels_for, paired, select, sha, trial_uuids


def metrics(complete, empty_positive=0, empty_negative=0, forbidden=0):
    return dict(complete_evidence_count=complete, empty_answerable_count=empty_positive,
                empty_negative_count=empty_negative, evidence_recall=complete / 10,
                forbidden_evidence_queries=forbidden, over_budget_queries=0)


def test_selection_has_safety_constraints_and_protocol_order():
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    scores = {k: metrics(4) for k in protocol['variants']}
    scores['baseline'] = metrics(5)
    scores['blend_35'] = metrics(7)
    scores['blend_65'] = metrics(7, empty_negative=2)
    scores['blend_65_gate_55'] = metrics(7, empty_negative=2)
    scores['blend_65_gate_70'] = metrics(9, empty_positive=2)
    scores['gate_70'] = metrics(10, forbidden=1)
    assert select(protocol, scores) == 'blend_65'


def test_dev_decodes_only_selected_records_and_test_checks_hash(tmp_path: Path):
    gold = tmp_path / 'labels.private.jsonl'
    gold.write_bytes(b'{"query_id":"test_hidden",invalid payload}\n{"query_id":"dev_visible","ok":true}\n')
    assert labels_for(tmp_path, {'dev_visible'}) == {'dev_visible': {'query_id': 'dev_visible', 'ok': True}}
    prefix = sha(gold)
    with pytest.raises(json.JSONDecodeError):
        labels_for(tmp_path, {'test_hidden'}, verify_file_digest=prefix)
    gold.write_bytes(b'{"query_id":"test_hidden"}\n')
    with pytest.raises(ValueError, match='digest mismatch'):
        labels_for(tmp_path, {'test_hidden'}, verify_file_digest=prefix)


def test_paired_diagnostic_retains_gains_and_losses():
    def row(query, variant, found):
        return dict(query_id=query, variant=variant, category='test', expected_events=[query],
                    returned_events=[query] if found else [], returned_ids=[query] if found else [],
                    complete_evidence=found, expects_empty=False)

    rows = [row('q1', 'baseline', True), row('q2', 'baseline', False),
            row('q1', 'selected', False), row('q2', 'selected', True)]
    result = paired(rows, 'selected')
    assert result['lost_complete'][0]['query_id'] == 'q1'
    assert result['newly_complete'][0]['query_id'] == 'q2'
    assert not result['now_empty'][0]['expects_empty']


def test_synthetic_ids_are_stable_unique_and_uuid_sized():
    a, b = trial_uuids(), trial_uuids()
    xs, ys = [a.uuid4().hex for _ in range(100)], [b.uuid4().hex for _ in range(100)]
    assert xs == ys
    assert len(set(xs)) == 100 and all(len(x) == 32 for x in xs)
