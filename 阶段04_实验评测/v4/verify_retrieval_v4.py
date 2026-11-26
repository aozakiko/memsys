"""Read back a completed V4 run and independently check scores and latencies."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
from statistics import fmean, quantiles
import sys


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def load_run(root):
    data = {}
    for split in ('dev', 'test'):
        info = root / f'{split}_summary.json'
        rows = root / f'{split}_queries.jsonl'
        info_json = json.loads(info.read_text(encoding='utf-8'))
        with rows.open('rb') as handle:
            values = [json.loads(line) for line in handle]
        data[split] = dict(info=info_json, info_sha256=digest(info), rows=values, rows_sha256=digest(rows))
    return data


def check_metrics(rows, score):
    require(len(rows) == score['queries'], 'Query count differs')
    answerable = [row for row in rows if row['expected_events']]
    negatives = [row for row in rows if row['expects_empty']]
    require(len(answerable) == score['answerable'] and len(negatives) == score['negative'], 'Denominators differ')
    rec = []
    complete = empty_answerable = empty_negative = 0
    for row in answerable:
        wanted, found = set(row['expected_events']), set(row['returned_events'])
        rec.append(len(wanted.intersection(found)) / len(wanted))
        complete += wanted <= found
        empty_answerable += not row['returned_ids']
    for row in negatives:
        empty_negative += not row['returned_ids']
    require(complete == score['complete_evidence_count'], 'Complete evidence count differs')
    require(empty_answerable == score['empty_answerable_count'], 'Answerable empty count differs')
    require(empty_negative == score['empty_negative_count'], 'Negative empty count differs')
    if rec:
        require(isclose(score['evidence_recall'], fmean(rec)), 'Evidence recall differs')
    require(score['forbidden_evidence_queries'] == 0 == sum(bool(row['forbidden_returned']) for row in rows),
            'Forbidden evidence returned')
    require(score['over_budget_queries'] == 0 == sum(row['used_budget'] > row['budget'] for row in rows),
            'Over budget')
    for field, series in score['latency'].items():
        values = [row[field] for row in rows]
        require(len(values) == series['n'] and isclose(max(values), series['max_ms']), f'{field} count or max differs')
        percentiles = quantiles(values, n=100, method='inclusive') if len(values) > 1 else values * 99
        for pct in (50, 95, 99):
            require(isclose(series[f'p{pct}_ms'], percentiles[pct-1]), f'{field} p{pct} differs')


def verify(root):
    root = Path(root)
    runs = load_run(root)
    freeze_path = root / 'freeze.json'
    freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
    dev, test = runs['dev'], runs['test']
    require(freeze['dev_summary_sha256'] == dev['info_sha256'] and freeze['dev_queries_sha256'] == dev['rows_sha256'],
            'Freeze does not match development summary and rows')
    require(test['info']['freeze_sha256'] == digest(freeze_path), 'Test does not match frozen selection digest')
    require(datetime.fromisoformat(freeze['frozen_at_utc']) <= datetime.fromisoformat(test['info']['started_at_utc']),
            'Test marked as started before freeze')
    require(dev['info']['fingerprints'] == test['info']['fingerprints'] == freeze['fingerprints'], 'Provenance differs')
    require(dev['info']['selected'] == test['info']['selected'] == freeze['selected'], 'Variant selection differs')
    require(set(dev['info']['groups']).isdisjoint(test['info']['groups']), 'Split groups overlap')
    require(len(dev['info']['groups']) == 6 and len(test['info']['groups']) == 12, 'Split group count differs')
    require(set(test['info']['results']) == {'baseline', freeze['selected']}, 'Unexpected test variants')
    result = dict(freeze_sha256=digest(freeze_path), selected=freeze['selected'], splits={})
    for split, run in runs.items():
        info, rows = run['info'], run['rows']
        expected = 96 if split == 'dev' else 192
        cases = Counter((row['query_id'], row['variant']) for row in rows)
        require(len(cases) == len(rows) and set(cases.values()) == {1}, f'{split}: duplicate query/config rows')
        require(len({row['query_id'] for row in rows}) == expected, f'{split}: wrong query IDs')
        require(not info['equivalence_mismatches'], f'{split}: backend mismatches')
        for variant, score in info['results'].items():
            subset = [row for row in rows if row['variant'] == variant]
            require(len(subset) == expected, f'{split}/{variant}: wrong sample size')
            check_metrics(subset, score)
            for category, score_by_cat in info['categories'][variant].items():
                check_metrics([row for row in subset if row['category'] == category], score_by_cat)
            if split == 'test':
                require(all(row['indexed_equals_scan'] for row in subset), f'{variant}: backend mismatch')
                require(Counter(row['first_backend'] for row in subset) == {'indexed': 96, 'scan': 96},
                        f'{variant}: unbalanced call order')
        if split == 'test':
            before = {row['query_id']: row for row in rows if row['variant'] == 'baseline'}
            after = {row['query_id']: row for row in rows if row['variant'] == freeze['selected']}
            for tag, a, b in [('newly_complete', False, True), ('lost_complete', True, False)]:
                computed = {qid for qid in before if before[qid]['complete_evidence'] is a and after[qid]['complete_evidence'] is b}
                recorded = {item['query_id'] for item in info['paired_transitions'].get(tag, [])}
                require(computed == recorded, f'{tag}: paired transitions differ')
        result['splits'][split] = dict(rows=len(rows), rows_sha256=run['rows_sha256'], summary_sha256=run['info_sha256'])
    return result


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: verify_retrieval_v4.py RESULT_DIR')
    print(json.dumps(verify(sys.argv[1]), ensure_ascii=False, indent=2))
