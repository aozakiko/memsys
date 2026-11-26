"""Re-query the exact fixed public stores with future-date visibility unfiltered.

This does not write new memories or use gold while querying. The original
question-date cutoff result remains intact as a separate diagnostic condition.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, shutil, statistics, time, uuid
import run_v2 as common

HERE = Path(__file__).resolve().parent


def persistent_digest(directory):
    return {str(p.relative_to(directory)): common.hash_file(p)
            for p in sorted(directory.rglob('*')) if p.is_file() and p.name != '.writer.lock'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-run', type=Path, required=True)
    options = parser.parse_args()
    source = options.source_run.resolve()
    old = common.read_json(source/'summary.json')
    if old.get('status') != 'completed' or old.get('source_changed'):
        raise ValueError('Only a completed unchanged source run can be reused')
    env = common.read_json(source/'environment.json')
    args = argparse.Namespace(**env['arguments'])
    # Original run paths were relative to the workspace, not this script's cwd.
    for name in ['embedding_path', 'tokenizer_path']:
        value = getattr(args, name, None)
        if value and not Path(value).is_absolute():
            setattr(args, name, str(common.ROOT/Path(value)))
    args.visibility = 'full_haystack'
    args.source_run = str(source)
    args.requery_protocol = 'Only as_of changes to max(question date, haystack dates); now remains question date.'
    if args.condition != 's_cleaned':
        raise ValueError('This protocol is restricted to full s_cleaned haystacks')
    out = HERE/'results'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_public_full_haystack_bge_'+uuid.uuid4().hex[:6])
    out.mkdir(parents=True)
    common.write_json(out/'environment.json', common.environment(args))
    snap = out/'source_snapshot'; snap.mkdir()
    for path in (common.S3/'memory_system').glob('*.py'):
        shutil.copyfile(path, snap/path.name)
    shutil.copyfile(__file__, snap/Path(__file__).name)
    shutil.copyfile(common.__file__, snap/'run_v2.py')
    before = common.source_hashes(); tick = time.perf_counter()
    groups = common.records(HERE/'public_prepared/s_cleaned/events_queries.public.jsonl')
    embedder, tokenizer = common.models(args)
    rows = []; persistence = []
    for index, group in enumerate(groups):
        original = source/'work'/group['group_id']
        target = out/'work'/group['group_id']
        shutil.copytree(original, target)
        disk_before = persistent_digest(target)
        store = common.make_store(target, args, embedder, tokenizer)
        visibility_time = max([group['question_date']]+[e['source_time'] for e in group['events']])
        try:
            for variant in args.variants:
                start = time.perf_counter()
                result = store.query(group['user_id'], 'question', group['question'],
                    as_of=visibility_time, now=group['question_date'], record_access=False,
                    top_k=args.top_k, token_budget=args.public_budget, candidate_count=40,
                    **common.VARIANTS[variant])
                elapsed = (time.perf_counter()-start)*1000
                sessions = list(dict.fromkeys(m['subject'] for m in result['memories']))
                rows.append(dict(question_id=group['group_id'], question=group['question'],
                    question_type=group['question_type'], variant=variant,
                    question_date=group['question_date'], as_of=visibility_time, now=group['question_date'],
                    input_memory_chunks=len(group['events']), returned_sessions=sessions,
                    returned_ids=[m['id'] for m in result['memories']], query_ms=elapsed,
                    budget_method=result['budget_method'], used_budget=result['used_tokens'],
                    budget=result['token_budget'], embedding_backend=result['embedding_backend'],
                    ann=result['ann'], memories=result['memories']))
        finally:
            store.close()
        disk_after = persistent_digest(target)
        persistence.append(dict(question_id=group['group_id'], disk_unchanged=disk_before == disk_after,
                                files_before=disk_before, files_after=disk_after))
        common.add_rows(out, rows)
        print(f'full haystack {index+1}/{len(groups)}, {len(rows)} retrievals', flush=True)
    # Gold is opened only after every store/query call is complete.
    labels = {x['question_id']:x for x in common.records(HERE/'public_prepared/s_cleaned/labels.private.jsonl')}
    for row in rows:
        expected = set(labels[row['question_id']]['answer_sessions'])
        returned = set(row['returned_sessions'])
        row.update(expected_support_sessions=sorted(expected),
            support_session_recall=len(expected & returned)/len(expected) if expected else None,
            all_support_sessions=bool(expected) and expected <= returned)
    common.add_rows(out, rows)
    metrics = {}
    for variant in args.variants:
        chosen = [r for r in rows if r['variant'] == variant]
        positive = [r for r in chosen if r['expected_support_sessions']]
        metrics[variant] = dict(questions=len(chosen),
            support_session_recall=statistics.mean(r['support_session_recall'] for r in positive),
            all_support_sessions_rate=statistics.mean(r['all_support_sessions'] for r in positive),
            mean_query_ms=statistics.mean(r['query_ms'] for r in chosen),
            p99_query_ms=common.percentile([r['query_ms'] for r in chosen], .99))
    common.write_json(out/'persistence_audit.json', persistence)
    unchanged = before == common.source_hashes()
    result = dict(experiment='author_public_support_session_retrieval',
        status='completed' if unchanged else 'provisional_source_changed', source_changed=not unchanged,
        source_before=before, source_after=common.source_hashes(), results=metrics,
        source_manifest=common.read_json(HERE/'public_prepared/s_cleaned/manifest.json'),
        visibility='full_haystack', reuses_source_run=str(source),
        source_summary_sha256=common.hash_file(source/'summary.json'),
        persistence_unchanged=all(x['disk_unchanged'] for x in persistence),
        source_work_reuse='A private copy is queried; persisted document embeddings reused; no precompute/write/ingest calls.',
        scope='Same fixed 20 questions and labels; supporting-session retrieval proxy, not official generated-answer scoring.',
        date_policy=args.requery_protocol, elapsed_seconds=time.perf_counter()-tick,
        runner_sha256=common.hash_file(__file__), helper_runner_sha256=common.hash_file(common.__file__))
    common.write_json(out/'summary.json', result)
    print(json.dumps(dict(output=str(out), **result), ensure_ascii=False, indent=2), flush=True)
    if not unchanged:
        raise RuntimeError('Source changed; retained as provisional')


if __name__ == '__main__':
    main()
