"""Read-only consistency audit of the indexed summaries against saved rows."""
from pathlib import Path
import hashlib, json, math, statistics

HERE = Path(__file__).resolve().parent


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path): return [json.loads(x) for x in path.read_text(encoding='utf-8').split('\n') if x.strip()]
def close(a, b): return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
def quantile(values, q):
    ordered=sorted(values); position=(len(ordered)-1)*q; lo=math.floor(position); hi=math.ceil(position)
    return ordered[lo]*(hi-position)+ordered[hi]*(position-lo) if lo!=hi else ordered[lo]


def main():
    index = read(HERE/'结果索引_v2.json'); results = []
    for key, record in index['experiments'].items():
        directory = HERE/record['path']; summary = read(directory/'summary.json')
        assert digest(directory/'summary.json') == record['summary_sha256']
        assert digest(directory/'source_snapshot'/record['runner_file']) == record['runner_sha256']
        for name, value in record['source_hashes'].items():
            assert digest(directory/'source_snapshot'/name) == value
        if record.get('helper_runner_sha256'):
            assert digest(directory/'source_snapshot/run_v2.py') == record['helper_runner_sha256']
        if summary['status'] != 'completed' or summary['source_changed']:
            audit = read(directory/'dependency_audit.json')
            assert audit['eligible_for_retrieval_analysis'] and audit['original_summary_sha256'] == digest(directory/'summary.json')
        if key.startswith(('campus_', 'public_')):
            raw = rows(directory/'raw_queries.jsonl')
            assert all(x['used_budget'] <= x['budget'] for x in raw)
            for variant, metrics in summary['results'].items():
                chosen = [x for x in raw if x['variant'] == variant]
                if key.startswith('campus_'):
                    positive = [x for x in chosen if x['expected_events']]
                    recall = statistics.mean(len(set(x['expected_events']) & set(x['returned_events']))/len(x['expected_events']) for x in positive)
                    complete = statistics.mean(set(x['expected_events']) <= set(x['returned_events']) for x in positive)
                    assert metrics['queries'] == len(chosen) and metrics['answerable'] == len(positive)
                    assert close(recall, metrics['evidence_recall']) and close(complete, metrics['complete_evidence_rate'])
                else:
                    positive = [x for x in chosen if x['expected_support_sessions']]
                    recall = statistics.mean(len(set(x['expected_support_sessions']) & set(x['returned_sessions']))/len(x['expected_support_sessions']) for x in positive)
                    complete = statistics.mean(set(x['expected_support_sessions']) <= set(x['returned_sessions']) for x in positive)
                    assert len(chosen) == metrics['questions'] == 20
                    assert close(recall, metrics['support_session_recall']) and close(complete, metrics['all_support_sessions_rate'])
            results.append(dict(experiment=key, checked_query_rows=len(raw), passed=True))
        elif key.startswith('query_only_revalidation_'):
            raw = rows(directory/'latency_samples.jsonl')
            assert len(raw) == summary['total_latency_samples'] == 600
            assert digest(directory/'latency_samples.jsonl') == summary['latency_samples_sha256']
            assert summary['persistence_unchanged']
            for group in summary['results']:
                chosen=[r for r in raw if r['n']==group['n'] and r['repeat']==group['repeat']]
                assert len(chosen)==group['queries']==100 and group['warmup_queries']==5
                assert [r['query_index'] for r in chosen]==list(range(100))
                assert all(r['course_key']==(r['query_index']*7919+r['repeat']*101)%r['n'] and r['record_access'] is False for r in chosen)
                samples=[r['latency_ms'] for r in chosen]
                assert all(x>=0 for x in samples)
                assert close(statistics.mean(samples),group['mean_query_ms'])
                for name,q in [('p50_query_ms',.5),('p95_query_ms',.95),('p99_query_ms',.99)]:
                    assert close(quantile(samples,q),group[name])
                assert sum(r['exact_fallback'] for r in chosen)==group['exact_fallbacks']
            persistence=read(directory/'persistence_audit.json')
            assert len(persistence)==6 and all(r['source_unchanged'] and r['copy_unchanged'] and r['original_before']==r['original_after']==r['copy_before']==r['copy_after'] for r in persistence)
            results.append(dict(experiment=key, checked_latency_samples=len(raw), mean_and_p50_p95_p99_recomputed=True, persisted_stores_unchanged=True, passed=True))
        else:
            raw = read(directory/'raw_scale.json')
            assert raw == summary['results']
            assert {r['n'] for r in raw} == {1000, 10000} and len(raw) == 6
            assert all(r['queries'] == 100 and r['warmup_queries'] == 5 for r in raw)
            assert all(close(r['n']/r['write_seconds'], r['writes_per_second']) for r in raw)
            results.append(dict(experiment=key, checked_scale_rows=len(raw), passed=True))
    report = dict(status='passed', checks=results,
        scope='Indexed summary hashes, frozen snapshots, row-level evidence metrics, budgets and scale arithmetic. This is not an independent human annotation or official QA evaluation.')
    (HERE/'结果一致性核验.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
