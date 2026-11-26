"""Recompute the paired benchmark summaries from the archived raw samples."""

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stat(rows, field):
    values = sorted(float(row[field]) for row in rows)
    result = dict(mean=statistics.fmean(values))
    for p in (.5, .95, .99):
        index = (len(values) - 1) * p
        lo, fraction = divmod(index, 1)
        lo = int(lo)
        result[f'p{round(p * 100)}'] = (1 - fraction) * values[lo] + fraction * values[math.ceil(index)]
    return result


def verify(folder):
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    raw = folder / 'latencies.jsonl'
    assert summary['status'] == 'completed' and file_sha(raw) == summary['samples_sha256']
    assert summary['source_before'] == summary['source_after']
    grouped = collections.defaultdict(list)
    for line in raw.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        grouped[row['size'], row['profile']].append(row)
    points = 0
    for result in summary['results']:
        assert result['read_only_verified']
        for group in result['groups']:
            rows = grouped.pop((result['size'], group['profile']))
            pairs = collections.defaultdict(list)
            for row in rows:
                pairs[row['query_index']].append(row)
            assert len(pairs) == group['paired_queries'] == summary['queries_per_profile']
            assert set(pairs) == set(range(summary['queries_per_profile']))
            for idx, pair in pairs.items():
                assert len(pair) == 2 and [p['execution_order'] for p in pair] == [1, 2]
                assert [p['backend'] for p in pair] == (['indexed', 'scan'] if idx % 2 else ['scan', 'indexed'])
                assert pair[0]['eligible_records'] == pair[1]['eligible_records']
                assert pair[0]['course_key'] == pair[1]['course_key']
                assert pair[0]['exact_fallback'] == pair[1]['exact_fallback']
                assert len(pair[0]['response_sha256']) == 64
                assert pair[0]['response_sha256'] == pair[1]['response_sha256']
            for backend, expected in group['metrics'].items():
                subset = [r for r in rows if r['backend'] == backend]
                assert len(subset) == expected['samples']
                assert sorted({p['eligible_records'] for p in subset}) == expected['eligible']
                assert sum(r['exact_fallback'] for r in subset) == expected['exact_fallbacks']
                for field in ('query_ms', 'temporal_ms'):
                    for key, value in stat(subset, field).items():
                        assert math.isclose(value, expected[field][key], abs_tol=1e-10, rel_tol=1e-10)
            points += len(rows)
    assert not grouped
    return points


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    print(f'{verify(args.run)} raw timing points verified')
