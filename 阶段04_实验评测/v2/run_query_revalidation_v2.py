"""Query-only latency revalidation of private copies of six fixed scale stores.

No write/ingest/replay is performed. The original write experiment and its
aggregated P99 remain unchanged. Every timed latency is persisted separately.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, importlib.metadata, json, os, platform, shutil, statistics, sys, time, uuid

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
S3 = ROOT/'阶段03_系统实现'; sys.path.insert(0, str(S3))
from memory_system import MemoryStore


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path): return json.loads(path.read_text(encoding='utf-8'))
def save(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
def source_hashes(): return {p.name:digest(p) for p in sorted((S3/'memory_system').glob('*.py'))}
def disk_hashes(path): return {str(p.relative_to(path)):digest(p) for p in sorted(path.rglob('*')) if p.is_file()}
def quantile(values, q):
    ordered = sorted(values); position = (len(ordered)-1)*q; low = int(position); high = min(len(ordered)-1, low+1)
    return ordered[low]+(ordered[high]-ordered[low])*(position-low)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--queries', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()
    if args.queries != 100 or args.warmup != 5:
        raise ValueError('This fixed revalidation protocol requires 5 warmups and 100 timed queries per store')
    original = args.source_run.resolve(); previous = read(original/'summary.json')
    if previous['status'] != 'completed' or previous['source_changed']:
        raise ValueError('Only the completed unchanged scale run can be revalidated')
    configurations = [(r['n'], r['repeat'], r['checkpoint_every']) for r in previous['results']]
    if sorted((n,r) for n,r,c in configurations) != [(n,r) for n in [1000,10000] for r in range(3)]:
        raise ValueError('Expected the six original scale stores')
    before = source_hashes()
    for module in ['store.py','vector.py','lexical.py','tokenization.py']:
        if before[module] != previous['source_before'][module]:
            raise ValueError('Retrieval dependency differs from the source scale experiment: '+module)
    out = HERE/'results'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_query_only_revalidation_hash_'+uuid.uuid4().hex[:6])
    out.mkdir(parents=True); snap = out/'source_snapshot'; snap.mkdir()
    for path in (S3/'memory_system').glob('*.py'): shutil.copyfile(path, snap/path.name)
    shutil.copyfile(__file__, snap/Path(__file__).name)
    save(out/'environment.json', dict(at_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version, platform=platform.platform(), logical_cpus=os.cpu_count(),
        numpy_version=importlib.metadata.version('numpy'), source_hashes=before,
        arguments=dict(command='query_revalidation', backend='hash', lexical_backend='bm25',
            source_run=str(original), queries=100, warmup=5, record_access=False),
        cpu_condition='Root 1.5B inference exited before measurement; root only editing Markdown and reading small JSON. No concurrent neural inference or large-file hash by root. Background workstation tasks are not controlled.'))
    all_points = []; metrics = []; audits = []; started = time.perf_counter()
    for n, repeat, checkpoint in configurations:
        source = original/'work'/f'n{n}_r{repeat}'; target = out/'work'/f'n{n}_r{repeat}'
        original_before = disk_hashes(source)
        shutil.copytree(source, target)
        copied_before = disk_hashes(target)
        assert original_before == copied_before
        store = MemoryStore(target, vector_backend='hash', lexical_backend='bm25', checkpoint_every=checkpoint)
        warm = []; points = []
        try:
            def query(key):
                return store.query('scale_v2','s2',f'Course{key} laboratory',entity=f'Course{key}',
                    record_access=False, token_budget=6000)
            for j in range(5):
                key = (j*7919+repeat*101)%n; tick = time.perf_counter(); query(key)
                warm.append(dict(query_index=j, course_key=key, latency_ms=(time.perf_counter()-tick)*1000))
            for j in range(100):
                key = (j*7919+repeat*101)%n; tick = time.perf_counter(); result = query(key)
                elapsed = (time.perf_counter()-tick)*1000
                points.append(dict(n=n, repeat=repeat, query_index=j, course_key=key,
                    query=f'Course{key} laboratory', entity=f'Course{key}', latency_ms=elapsed,
                    exact_fallback=bool(result.get('ann',{}).get('exact_fallback')),
                    ann=result.get('ann',{}), record_access=False,
                    returned_memory_count=len(result['memories']), used_budget=result['used_tokens'],
                    budget=result['token_budget']))
        finally:
            store.close()
        copied_after = disk_hashes(target); original_after = disk_hashes(source)
        audits.append(dict(n=n, repeat=repeat, source_unchanged=original_before==original_after,
            copy_unchanged=copied_before==copied_after, original_before=original_before,
            original_after=original_after, copy_before=copied_before, copy_after=copied_after))
        latency = [p['latency_ms'] for p in points]
        metrics.append(dict(n=n, repeat=repeat, queries=len(points), warmup_queries=5,
            mean_query_ms=statistics.mean(latency), p50_query_ms=quantile(latency,.5),
            p95_query_ms=quantile(latency,.95), p99_query_ms=quantile(latency,.99),
            exact_fallbacks=sum(p['exact_fallback'] for p in points), warmup_measurements=warm))
        all_points.extend(points)
        (out/'latency_samples.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in all_points), encoding='utf-8')
        save(out/'persistence_audit.json', audits); save(out/'raw_query_groups.json', metrics)
        print(json.dumps(metrics[-1]), flush=True)
    after = source_hashes(); unchanged = before == after
    preserved = all(a['source_unchanged'] and a['copy_unchanged'] for a in audits)
    summary = dict(experiment='query_only_latency_revalidation',
        status='completed' if unchanged and preserved else 'provisional_changed',
        source_changed=not unchanged, source_before=before, source_after=after,
        results=metrics, total_latency_samples=len(all_points), persistence_unchanged=preserved,
        source_scale_run=str(original), source_scale_summary_sha256=digest(original/'summary.json'),
        latency_samples_sha256=digest(out/'latency_samples.jsonl'),
        runner_sha256=digest(Path(__file__)), elapsed_seconds=time.perf_counter()-started,
        scope='Query-only revalidation on copied persisted hash/BM25 stores, no new writes, 5 warmups and 100 timed points per store. Does not replace the original write experiment or its P99.',
        quantile_method='Linear interpolation at (N-1)*q; all timed points retained for independent recomputation.')
    save(out/'summary.json', summary); print('OUTPUT '+str(out), flush=True)
    if not unchanged or not preserved:
        raise RuntimeError('Source or stored bytes changed; retained as provisional')


if __name__ == '__main__':
    main()
