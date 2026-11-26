"""Paired scan/index queries on the same snapshot, with raw latency samples."""

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1] / '阶段03_系统实现'
sys.path.insert(0, str(APP))
from memory_system import MemoryStore


PROFILES = {'historical_selective': '2026-10-15', 'current_broad': '2026-11-26'}
NOW = '2026-11-26'
BACKENDS = ('scan', 'indexed')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def hashes(root, pattern):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob(pattern)) if p.is_file()}


def data(n):
    rows = []
    for i in range(n):
        kind = i % 100
        rows.append(dict(
            content=f'Synthetic Course{i} laboratory B{i % 43} assignment.',
            subject=f'Course{i}', predicate='laboratory', object=f'B{i % 43}',
            valid_from='2026-10-01' if kind < 2 else '2026-11-01',
            valid_to='2026-11-01' if kind == 1 else None,
        ))
    return rows


class BatchExtractor:
    name = 'deterministic_benchmark_fixtures'

    def extract(self, text, user, now):
        return self.rows


def quantile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    return ordered[lower] + (position - lower) * (ordered[math.ceil(position)] - ordered[lower])


def metrics(samples):
    def stats(name):
        values = [row[name] for row in samples]
        return {'mean': statistics.mean(values), **{f'p{p}': quantile(values, p / 100) for p in (50, 95, 99)}}
    return dict(samples=len(samples), eligible=sorted({r['eligible_records'] for r in samples}),
                query_ms=stats('query_ms'), temporal_ms=stats('temporal_ms'),
                exact_fallbacks=sum(row['exact_fallback'] for row in samples))


def benchmark(root, n, queries, warmup, points):
    extractor = BatchExtractor()
    setup_start = perf_counter()
    with MemoryStore(root, extractor=extractor, checkpoint_every=0) as store:
        rows = data(n)
        partitions = [[], [], [], []]
        for i, row in enumerate(rows):
            # Mix same-user shared, same-session private, another user's rows,
            # and a private session that the query may not see.
            partitions[i % 4].append(row)
        for i, partition in enumerate(partitions):
            for start in range(0, len(partition), 250):
                extractor.rows = partition[start:start + 250]
                store.ingest('foreign' if i == 2 else 'student', 'study' if i == 1 else 'source',
                             'synthetic fixtures', shared=i == 0, now=NOW)
    setup_seconds = perf_counter() - setup_start
    before = hashes(root, '*')
    with MemoryStore(root, checkpoint_every=0) as store:
        snapshot = store.snapshot(include_archived=False)
        if len(snapshot.memories) != n:
            raise RuntimeError('fixture count mismatch')

        def query(profile, key, backend):
            start = perf_counter()
            result = store.query('student', 'study', f'Course{key} laboratory', entity=f'Course{key}',
                                 as_of=PROFILES[profile], now=NOW, snapshot=snapshot, top_k=3,
                                 token_budget=4000, record_access=False, temporal_backend=backend)
            wall = (perf_counter() - start) * 1000
            temporal = result.pop('temporal')
            result.pop('latency_ms')
            evidence = json.dumps(result, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            return result, dict(backend=backend, query_ms=wall, temporal_ms=temporal['latency_ms'],
                                eligible_records=temporal['eligible_records'],
                                response_sha256=hashlib.sha256(evidence).hexdigest(),
                                exact_fallback=bool(result['ann'].get('exact_fallback')))

        def pair(profile, key, reverse=False):
            backends = BACKENDS[::-1] if reverse else BACKENDS
            results = [query(profile, key, backend) for backend in backends]
            (left, a), (right, b) = results
            if left != right or a['eligible_records'] != b['eligible_records']:
                raise RuntimeError(f'result mismatch at {n=}, {profile=}, {key=}')
            return a, b

        # Label the first timing honestly: scan also builds shared route caches;
        # indexed follows on those warm caches and pays its own lazy build.
        first = pair('historical_selective', 0)
        groups = []
        for profile in PROFILES:
            step = 100 if profile == 'historical_selective' else 4
            count = (n - 1) // step + 1
            for i in range(warmup):
                pair(profile, ((i * 7919) % count) * step, reverse=bool(i % 2))
            rows = []
            for i in range(queries):
                key = ((i * 7919) % count) * step
                for order, row in enumerate(pair(profile, key, reverse=bool(i % 2))):
                    row.update(size=n, profile=profile, query_index=i, course_key=key, execution_order=order + 1)
                    points.write(json.dumps(row) + '\n')
                    rows.append(row)
            group = dict(size=n, profile=profile, as_of=PROFILES[profile], paired_queries=queries,
                         metrics={name: metrics([r for r in rows if r['backend'] == name]) for name in BACKENDS})
            print(json.dumps(group), flush=True)
            groups.append(group)
        if store.snapshot(include_archived=False).seq != snapshot.seq:
            raise RuntimeError('query unexpectedly changed snapshot sequence')
    if before != hashes(root, '*'):
        raise RuntimeError('query or close unexpectedly changed persisted files')
    return dict(size=n, setup_seconds=setup_seconds,
                first_pair_not_cold_comparison=first, groups=groups, read_only_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory for JSON summary and raw JSONL')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1000, 10000])
    parser.add_argument('--queries', type=int, default=100, help='Timed pairs per size/profile')
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()
    if min(args.sizes) < 100 or args.queries < 1 or args.warmup < 1:
        parser.error('sizes must be at least 100; queries and warmup must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    src = APP / 'memory_system'
    before = hashes(src, '*.py')
    runner = digest(Path(__file__))
    samples = args.output / 'latencies.jsonl'
    with samples.open('x', encoding='utf-8', newline='\n') as points, TemporaryDirectory(prefix='memsys-temporal-') as tmp:
        results = [benchmark(Path(tmp) / f'store_{i}', n, args.queries, args.warmup, points)
                   for i, n in enumerate(args.sizes)]
    after = hashes(src, '*.py')
    unchanged = before == after and runner == digest(Path(__file__))
    payload = dict(status='completed' if unchanged else 'provisional_source_changed',
                   source_before=before, source_after=after, runner_sha256=runner,
                   samples_sha256=digest(samples), python=platform.python_version(), host=platform.platform(),
                   logical_cpus=os.cpu_count(), embedding='hash', lexical='bm25',
                   queries_per_profile=args.queries, warmup_pairs=args.warmup, results=results,
                   scope='Same fixed read-only snapshot and query pairs; single-process synthetic CPU workload. '
                         'Setup and first pair separated from warm latency. No service latency threshold inferred.')
    (args.output / 'summary.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    if not unchanged:
        raise RuntimeError('source changed')


if __name__ == '__main__':
    main()
