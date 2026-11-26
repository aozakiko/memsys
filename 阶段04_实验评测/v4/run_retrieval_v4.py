"""Select on campus development groups, freeze the config, then score on test."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from itertools import count
import json
import platform
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID


HERE = Path(__file__).resolve().parent
APP = HERE.parents[1] / '阶段03_系统实现'
PROTOCOL = HERE / 'protocol_v4.json'
LABEL_PREFIX = re.compile(rb'^\{"query_id":\s*"([a-zA-Z0-9_]+)"')
sys.path.insert(0, str(APP))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    with path.open('rb') as handle:
        for raw in handle:
            if raw.strip():
                yield json.loads(raw)


def save(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def save_rows(path, rows):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def source_hashes():
    return {path.name: sha(path) for path in sorted((APP / 'memory_system').glob('*.py'))}


def asset_hashes(path, filenames):
    return {name: sha(path / name) for name in filenames}


def data_manifest(directory):
    manifest = read_json(directory / 'manifest.json')
    for field in ('events.jsonl', 'queries.public.jsonl'):
        if sha(directory / field) != manifest['files'][field]:
            raise ValueError(f'Frozen public input digest mismatch: {field}')
    return {'manifest_sha256': sha(directory / 'manifest.json'), 'files': manifest['files']}


def fingerprints(args):
    return {
        'protocol_sha256': sha(PROTOCOL),
        'runner_sha256': sha(Path(__file__)),
        'source_sha256': source_hashes(),
        'public_input_and_expected_gold': data_manifest(args.data_dir),
        'embedding_backend': args.backend,
        'embedding_files_sha256': asset_hashes(args.embedding_path, (
            'config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
            'special_tokens_map.json', 'vocab.txt',
        )) if args.backend == 'bge' else {},
        'tokenizer_files_sha256': asset_hashes(args.tokenizer_path, ('tokenizer.json', 'tokenizer_config.json'))
        if args.tokenizer_path else {},
    }


def software_environment():
    packages = {}
    for name in ('torch', 'transformers', 'tokenizers', 'numpy'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), os=platform.system(), release=platform.release(),
                architecture=platform.machine(), versions=packages)


def labels_for(directory, query_ids, *, verify_file_digest=None):
    """Decode only selected labels; inspect skipped records' ID prefix only."""
    path = directory / 'labels.private.jsonl'
    if verify_file_digest is not None and sha(path) != verify_file_digest:
        raise ValueError('Frozen gold digest mismatch')
    labels = {}
    with path.open('rb') as handle:
        for raw in handle:
            prefix = LABEL_PREFIX.match(raw)
            if prefix is None:
                raise ValueError('Gold record has no expected query ID prefix')
            query_id = prefix.group(1).decode('ascii')
            if query_id not in query_ids:
                continue
            if query_id in labels:
                raise ValueError(f'Duplicate label: {query_id}')
            label = json.loads(raw)
            if label['query_id'] != query_id:
                raise ValueError('Gold prefix does not match decoded record')
            labels[query_id] = label
    if set(labels) != query_ids:
        raise ValueError('Labels do not cover the selected query IDs')
    return labels


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    i = (len(values) - 1) * q
    start = int(i)
    end = min(start + 1, len(values) - 1)
    return values[start] + (i - start) * (values[end] - values[start])


def latency(rows, field):
    vals = [row[field] for row in rows]
    return dict(n=len(vals), p50_ms=percentile(vals, .50), p95_ms=percentile(vals, .95),
                p99_ms=percentile(vals, .99), max_ms=max(vals) if vals else None)


def summarize(rows):
    answered = [r for r in rows if r['expected_events']]
    negatives = [r for r in rows if r['expects_empty']]
    complete = sum(r['complete_evidence'] for r in answered)
    empty_answers = sum(not r['returned_ids'] for r in answered)
    empty_negatives = sum(not r['returned_ids'] for r in negatives)
    groups = {}
    for metric in ('query_ms', 'scan_ms', 'indexed_filter_ms', 'scan_filter_ms'):
        if rows and metric in rows[0]:
            groups[metric] = latency(rows, metric)
    return dict(queries=len(rows), answerable=len(answered), negative=len(negatives),
                complete_evidence_count=complete, empty_answerable_count=empty_answers,
                empty_negative_count=empty_negatives,
                complete_evidence_rate=complete / len(answered) if answered else None,
                empty_answerable_rate=empty_answers / len(answered) if answered else None,
                empty_negative_rate=empty_negatives / len(negatives) if negatives else None,
                evidence_recall=statistics.mean(r['evidence_recall'] for r in answered) if answered else None,
                forbidden_evidence_queries=sum(bool(r['forbidden_returned']) for r in rows),
                over_budget_queries=sum(r['used_budget'] > r['budget'] for r in rows),
                latency=groups)


def select(protocol, scores):
    choice = protocol['selection']
    max_empty = scores['baseline']['empty_answerable_count'] + choice['max_extra_empty_answerable_queries']
    eligible = [name for name in protocol['variants']
                if scores[name]['empty_answerable_count'] <= max_empty
                and (not choice['must_have_zero_forbidden_evidence'] or not scores[name]['forbidden_evidence_queries'])
                and not scores[name]['over_budget_queries']]
    if not eligible:
        raise ValueError('No development configuration passed the constraints')
    return max(eligible, key=lambda name: tuple(scores[name][metric] for metric in choice['maximize_in_order']))


def trial_uuids():
    """Stable same-length IDs within each synthetic run, including tie-breaks."""
    sequence = count(1)

    def next_uuid():
        digest = hashlib.sha256(f'v4-campus-{next(sequence)}'.encode('ascii')).digest()
        return UUID(bytes=digest[:16], version=4)

    return SimpleNamespace(uuid4=next_uuid)


def evaluate(args, protocol, variants, *, labels_sha=None):
    from memory_system import MemoryStore

    fixed = protocol['fixed_software_choices']
    embedder = tokenizer = None
    if args.backend == 'bge':
        from memory_system.vector import TransformersEmbedding
        embedder = TransformersEmbedding(args.embedding_path, batch_size=fixed['embedding_batch_size'],
                                        threads=fixed['embedding_threads'])
    if args.tokenizer_path:
        from memory_system.tokenization import HuggingFaceTokenizer
        tokenizer = HuggingFaceTokenizer(args.tokenizer_path)

    events = list(read_rows(args.data_dir / 'events.jsonl'))
    dev_users = {g['user_id'] for g in events if g['split'] == 'dev'}
    test_users = {g['user_id'] for g in events if g['split'] == 'test'}
    if dev_users & test_users:
        raise ValueError('Development and test users overlap')
    groups = [g for g in events if g['split'] == args.split]
    group_queries = defaultdict(list)
    for query in read_rows(args.data_dir / 'queries.public.jsonl'):
        if {'answer', 'evidence_events', 'expects_empty', 'forbidden_events'} & query.keys():
            raise ValueError('Gold fields leaked into public query')
        if query['split'] == args.split:
            group_queries[query['group_id']].append(query)
    rows = []
    with tempfile.TemporaryDirectory(prefix='memsys-v4-campus-') as tmp:
        for i, group in enumerate(groups, 1):
            opts = dict(checkpoint_every=fixed['checkpoint_every'], lexical_backend=fixed['lexical_backend'],
                        default_tokenizer=tokenizer)
            if embedder is not None:
                opts['embedder'] = embedder
            with (patch('memory_system.store.uuid', trial_uuids()),
                  MemoryStore(Path(tmp) / group['group_id'], **opts) as store):
                applied = 0
                provenance = defaultdict(set)

                def write(event, user_id):
                    result = store.write(user_id, event['session_id'], event['content'],
                                         now=event['write']['valid_from'], **event['write'])
                    provenance[result['id']].add(event['event_id'])

                write(group['foreign_event'], group['foreign_event']['user_id'])
                qs = sorted(group_queries[group['group_id']], key=lambda row: row['after_event'])
                for q_index, q in enumerate(qs):
                    if q['user_id'] != group['user_id']:
                        raise ValueError('Query does not match group identity')
                    pending = group['events'][applied:q['after_event']]
                    if pending:
                        store.precompute_embeddings([event['content'] for event in pending])
                    for event in pending:
                        write(event, group['user_id'])
                        applied += 1
                    options = {**q['options'], 'now': q['options']['as_of']}
                    if tokenizer is not None:
                        options['token_budget'] = protocol['budget'][str(options['token_budget'])]
                    snap = store.snapshot(include_archived=False)
                    for variant_n, variant in enumerate(variants):
                        backends = ['indexed'] if args.split == 'dev' else ['indexed', 'scan']
                        if (q_index + variant_n + i) % 2:
                            backends.reverse()
                        calls = {}
                        for backend in backends:
                            started = time.perf_counter_ns()
                            result = store.query(q['user_id'], q['session_id'], q['text'], snapshot=snap,
                                                 record_access=False, temporal_backend=backend,
                                                 **options, **protocol['variants'][variant])
                            calls[backend] = (result, (time.perf_counter_ns() - started) / 1e6)
                        found, ms = calls['indexed']
                        ids = [m['id'] for m in found['memories']]
                        row = dict(query_id=q['query_id'], category=q['category'], group_id=group['group_id'],
                                   variant=variant, snapshot_seq=found['snapshot_seq'], eligible_records=found['temporal']['eligible_records'],
                                   returned_ids=ids, returned_events=sorted({event for key in ids for event in provenance[key]}),
                                   budget=found['token_budget'], used_budget=found['used_tokens'], budget_method=found['budget_method'],
                                   ann=found['ann'], candidate_count=found['candidate_count'], query_ms=ms,
                                   ranking=found.get('ranking'),
                                   indexed_filter_ms=found['temporal']['latency_ms'])
                        if 'scan' in calls:
                            scan, scan_ms = calls['scan']
                            equivalent = all(found[k] == scan[k] for k in found if k not in ('latency_ms', 'temporal'))
                            equivalent = equivalent and found['temporal']['eligible_records'] == scan['temporal']['eligible_records']
                            row.update(scan_ms=scan_ms, scan_filter_ms=scan['temporal']['latency_ms'],
                                       first_backend=backends[0], indexed_equals_scan=equivalent)
                            if not equivalent:
                                row['scan_returned_ids'] = [item['id'] for item in scan['memories']]
                        rows.append(row)
                    if store.snapshot(include_archived=False).seq != snap.seq:
                        raise ValueError('A read-only retrieval changed the durable sequence')
            print(f'{args.split}: {i}/{len(groups)} groups, {len(rows)} query/config rows', flush=True)

    labels = labels_for(args.data_dir, {r['query_id'] for r in rows}, verify_file_digest=labels_sha)
    for r in rows:
        label = labels[r['query_id']]
        need, found = set(label['evidence_events']), set(r['returned_events'])
        r.update(expected_events=sorted(need), expects_empty=label['expects_empty'],
                 evidence_recall=len(need & found) / len(need) if need else None,
                 complete_evidence=bool(need) and need <= found,
                 forbidden_returned=sorted(found & set(label['forbidden_events'])))
    return rows, labels


def paired(rows, selected):
    def index(variant):
        return {r['query_id']: r for r in rows if r['variant'] == variant}

    base, chosen = index('baseline'), index(selected)
    if base.keys() != chosen.keys():
        raise ValueError('Unpaired query/config results')
    out = defaultdict(list)
    for key, before in base.items():
        after = chosen[key]
        if before['complete_evidence'] != after['complete_evidence']:
            tag = 'newly_complete' if after['complete_evidence'] else 'lost_complete'
            out[tag].append(dict(query_id=key, category=before['category'], before=before['returned_events'],
                                 after=after['returned_events'], expected=before['expected_events']))
        if bool(before['returned_ids']) != bool(after['returned_ids']):
            tag = 'now_empty' if not after['returned_ids'] else 'no_longer_empty'
            out[tag].append(dict(query_id=key, category=before['category'], expects_empty=before['expects_empty']))
    return dict(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('dev', 'test'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--data-dir', type=Path, default=HERE.parent / 'v2/data')
    parser.add_argument('--backend', choices=('bge', 'hash'), default='bge')
    parser.add_argument('--embedding-path', type=Path, default=APP / 'models/bge-small-zh-v1.5')
    parser.add_argument('--tokenizer-path', type=Path)
    args = parser.parse_args(argv)
    if args.backend == 'bge' and not args.tokenizer_path:
        parser.error('BGE run requires the Qwen tokenizer path')
    protocol = read_json(PROTOCOL)
    fingerprint = fingerprints(args)
    started_at = now_utc()
    env = software_environment()
    out = args.output
    if args.split == 'dev':
        out.mkdir(parents=True, exist_ok=False)
        variants = list(protocol['variants'])
        gold_digest_for_test = None
    else:
        freeze = read_json(out / 'freeze.json')
        if freeze['fingerprints'] != fingerprint or freeze['environment'] != env:
            raise ValueError('The test environment/data/code differs from the development freeze')
        if freeze['dev_summary_sha256'] != sha(out / 'dev_summary.json') or freeze['dev_queries_sha256'] != sha(out / 'dev_queries.jsonl'):
            raise ValueError('Frozen development outputs changed')
        selected = select(protocol, read_json(out / 'dev_summary.json')['results'])
        if selected != freeze['selected'] or freeze['options'] != protocol['variants'][selected]:
            raise ValueError('Frozen selection does not match the development scores and protocol')
        variants = list(dict.fromkeys(('baseline', selected)))
        gold_digest_for_test = fingerprint['public_input_and_expected_gold']['files']['labels.private.jsonl']
        if (out / 'test_queries.jsonl').exists() or (out / 'test_summary.json').exists():
            raise FileExistsError('Test results already exist; preserve them')
    rows, labels = evaluate(args, protocol, variants, labels_sha=gold_digest_for_test)
    if fingerprint != fingerprints(args):
        raise ValueError('Code, protocol, inputs or model assets changed during the run')
    expected = 96 if args.split == 'dev' else 192
    if len(labels) != expected or len(rows) != expected * len(variants):
        raise ValueError('Wrong query/config count')
    split_groups = {r['group_id'] for r in rows}
    results = {v: summarize([r for r in rows if r['variant'] == v]) for v in variants}
    categories = {v: {cat: summarize([r for r in rows if r['variant'] == v and r['category'] == cat])
                      for cat in sorted({r['category'] for r in rows})} for v in variants}
    mismatches = [r['query_id'] for r in rows if not r.get('indexed_equals_scan', True)]
    summary = dict(split=args.split, started_at_utc=started_at, finished_at_utc=now_utc(),
                   environment=env, groups=sorted(split_groups), fingerprints=fingerprint,
                   results=results, categories=categories, equivalence_mismatches=mismatches)
    if args.split == 'dev':
        selected = select(protocol, results)
    else:
        summary.update(paired_transitions=paired(rows, selected), freeze_sha256=sha(out / 'freeze.json'))
    summary['selected'] = selected
    save_rows(out / f'{args.split}_queries.jsonl', rows)
    save(out / f'{args.split}_summary.json', summary)
    if args.split == 'dev':
        save(out / 'freeze.json', dict(frozen_at_utc=now_utc(), environment=env, selected=selected,
             options=protocol['variants'][selected], fingerprints=fingerprint,
             dev_summary_sha256=sha(out / 'dev_summary.json'), dev_queries_sha256=sha(out / 'dev_queries.jsonl'),
             gold_scope='Development labels decoded only; test labels have not been decoded by this command.'))
    print(json.dumps(dict(selected=selected, results=results, mismatches=len(mismatches)), ensure_ascii=False))
    return int(bool(mismatches) or any(r['forbidden_evidence_queries'] or r['over_budget_queries'] for r in results.values()))


if __name__ == '__main__':
    raise SystemExit(main())
