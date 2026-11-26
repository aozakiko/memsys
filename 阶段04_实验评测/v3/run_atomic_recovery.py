"""Run process-kill experiments for atomic ingest and rebuild checks."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time


HERE = Path(__file__).resolve().parent
USER, SESSION = 'recovery', 'session-a'
START, CHANGE, NOW, OCCURRED = (f'2026-{month}-01T00:00:00+00:00' for month in ('01', '04', '06', '02'))
FAILPOINTS = {
    'before_wal_append': False,
    'torn_wal_prefix': False,
    'after_wal_fsync': True,
    'after_segment_fsync': True,
    'after_publish': True,
    'checkpoint_before_replace': True,
    'checkpoint_after_replace': True,
    'after_ack': True,
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def runtime(system_dir):
    if system_dir is None:
        locations = (path for parent in HERE.parents for path in (parent, parent / '阶段03_系统实现'))
        system_dir = next(path for path in locations if (path / 'memory_system' / 'store.py').is_file())
    system_dir = system_dir.resolve()
    sys.path.insert(0, str(system_dir))
    from memory_system import MemoryStore
    from memory_system.store import canonical
    return system_dir, MemoryStore, canonical


def source_hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / 'memory_system').glob('*.py'))}


def batches(number):
    course = dict(content=f'course_token_{number} desk', subject=f'Course{number}', predicate='desk',
                  object=f'Desk{number}', valid_from=START)
    episode = dict(content=f'episode_token_{number} workshop', kind='episode',
                   subject=f'Workshop{number}', predicate='completed', object=f'Workshop{number}',
                   event_time=OCCURRED, valid_from=START)
    extra = [dict(content='Newtown city', subject='City', predicate='city', object='Newtown',
                  valid_from=CHANGE, correction=True)] if number == 0 else []
    return [course, course.copy(), episode, *extra]


class FixtureExtractor:
    name = 'deterministic_atomic_recovery_fixture'

    def extract(self, text, user_id, now=None):
        return batches(int(text))


def batch_write(store, number):
    result = store.ingest(USER, SESSION, str(number), now=NOW)
    rows = result['results']
    actions = [r['action'] for r in rows]
    expected = ['inserted', 'duplicate', 'inserted'] + (['updated'] if number == 0 else [])
    require(actions == expected, f'batch {number}: unexpected operation results {actions}')
    require(rows[0]['id'] == rows[1]['id'], f'batch {number}: dedup did not share an ID')
    require({r['seq'] for r in rows} == {result['seq']}, f'batch {number}: split transaction sequence')
    return dict(batch=number, seq=result['seq'], ids=[r['id'] for r in rows], actions=actions)


def seed(MemoryStore, work):
    with MemoryStore(work / 'store', checkpoint_every=0) as store:
        fixtures = [(USER, SESSION, 'Oldtown'), (USER, 'session-b', 'PrivateB'),
                    ('other-user', SESSION, 'PrivateOther')]
        ids = [store.write(user, session, value, subject='City', predicate='city',
                           object=value, valid_from=START, now=START)['id']
               for user, session, value in fixtures]
        return store.snapshot().seq, ids


def receipt(work, result):
    with (work / 'ack.jsonl').open('ab', buffering=0) as file:
        file.write(json.dumps(result, allow_nan=False).encode('ascii') + b'\n')
        os.fsync(file.fileno())


def worker(MemoryStore, canonical, work, point):
    os.environ.pop('MEMORY_SYSTEM_CRASH_AT', None)
    store = MemoryStore(work / 'store', extractor=FixtureExtractor(),
                        checkpoint_every=int(point.startswith('checkpoint_')))

    def pause():
        (work / 'paused').touch()
        threading.Event().wait(90)
        raise RuntimeError('parent did not terminate paused child')

    if point == 'random':
        receipt(work, batch_write(store, 0))
        (work / 'ready').touch()
        deadline = time.monotonic() + 30
        while not (work / 'go').exists():
            if time.monotonic() > deadline:
                raise TimeoutError('parent did not release random worker')
            time.sleep(0.001)
        for number in range(1, 200):
            receipt(work, batch_write(store, number))
            time.sleep(0.003)
        raise RuntimeError('random worker ran to completion without termination')

    append, failpoint = store._append, store._failpoint

    def wrap_append(path, envelope):
        if path.name == 'wal.jsonl' and point in {'before_wal_append', 'torn_wal_prefix'}:
            if point == 'torn_wal_prefix':
                raw = canonical(envelope)
                with path.open('ab', buffering=0) as file:
                    file.write(raw[:len(raw)//2])
                    os.fsync(file.fileno())
            pause()
        append(path, envelope)

    def wrap_failpoint(name):
        if name == point:
            pause()
        failpoint(name)

    store._append, store._failpoint = wrap_append, wrap_failpoint
    receipt(work, batch_write(store, 0))
    if point == 'after_ack':
        pause()
    raise RuntimeError(f'fault injection did not reach {point}')


def wait_for(path, process):
    deadline = time.monotonic() + 20
    while not path.exists():
        if process.poll() is not None:
            _, error = process.communicate()
            raise RuntimeError(f'worker exited before {path.name}: {error.strip()}')
        if time.monotonic() > deadline:
            raise TimeoutError(f'worker did not reach {path.name}')
        time.sleep(0.001)


def terminate(root, work, point, delay):
    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--system-dir', str(root),
               '--worker-dir', str(work), '--worker-point', point]
    started = time.perf_counter()
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          encoding='utf-8', errors='replace') as process:
        try:
            wait_for(work / ('ready' if point == 'random' else 'paused'), process)
            if delay is not None:
                (work / 'go').touch()
                released = time.perf_counter()
                time.sleep(delay)
            require(process.poll() is None, 'worker finished before external termination')
            process.kill()
            actual_delay_ms = (time.perf_counter() - released) * 1000 if delay is not None else None
            _, error = process.communicate(timeout=10)
            require(process.returncode == (1 if os.name == 'nt' else -9) and not error,
                    f'unexpected termination status {process.returncode}: {error.strip()}')
            return dict(worker_returncode=process.returncode, actual_delay_ms=actual_delay_ms,
                        worker_lifetime_ms=(time.perf_counter() - started) * 1000)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=10)


def read_receipts(work):
    path = work / 'ack.jsonl'
    lines = path.read_bytes().splitlines(keepends=True) if path.exists() else []
    complete = [json.loads(line) for line in lines if line.endswith(b'\n')]
    return complete, sum(not line.endswith(b'\n') for line in lines)


def query(store, text, *, user=USER, session=SESSION, **kwargs):
    kwargs.setdefault('now', NOW)
    return store.query(user, session, text, token_budget=200000, candidate_count=100,
                       top_k=100, record_access=False, **kwargs)


def state_signature(state):
    return (state.seq, state.index_version, dict(state.memories), [dict(e) for e in state.events])


def inspect(store, base_seq, base_ids, receipts, point):
    state = store.snapshot()
    old_id, private_id, foreign_id = base_ids
    require(set(base_ids).issubset(state.memories), 'confirmed baseline IDs missing')
    require([state.memories[key].object for key in base_ids] == ['Oldtown', 'PrivateB', 'PrivateOther'],
            'confirmed baseline contents changed')
    persisted = state.seq - base_seq
    confirmed = len(receipts)
    require([r['batch'] for r in receipts] == list(range(confirmed)), 'non-contiguous receipt log')
    require(all(r['seq'] == base_seq + i + 1 for i, r in enumerate(receipts)), 'receipt sequence mismatch')
    require(confirmed <= persisted <= confirmed + 1, 'confirmed loss or multiple unconfirmed writes')
    if point != 'random':
        require(persisted == int(FAILPOINTS[point]), 'unexpected transaction count at injection point')
        require(confirmed == int(point == 'after_ack'), 'unexpected durable receipt at injection point')

    names = {(m.subject, m.object): m for m in state.memories.values() if m.id not in base_ids}
    expected_size = 2 * persisted + bool(persisted)
    require(len(names) == expected_size == len(state.memories) - len(base_ids), 'partial or duplicate batch')
    counts = Counter((e['memory_id'], e['event']) for e in state.events)
    expected_events = Counter((key, 'inserted') for key in base_ids)
    for i in range(persisted):
        course = names[(f'Course{i}', f'Desk{i}')]
        episode = names[(f'Workshop{i}', f'Workshop{i}')]
        require(course.access_count == 1 and episode.access_count == 0, 'duplicate access count mismatch')
        require(course.event_time is None and episode.public()['event_time'] == OCCURRED,
                'unknown/known event_time not preserved after recovery')
        require(episode.public()['valid_from'] == START and episode.public()['created_at'] == NOW,
                'event, valid and write time conflated')
        expected_events.update([(course.id, 'inserted'), (course.id, 'confirmed_duplicate'),
                                (episode.id, 'inserted')])
        ids = [course.id, course.id, episode.id]
        if i == 0:
            current = names[('City', 'Newtown')]
            require(current.replaces == (old_id,) and current.version == 2, 'fact version relationship lost')
            require(state.memories[old_id].status == 'superseded' and
                    state.memories[old_id].public()['valid_to'] == CHANGE, 'old fact not closed atomically')
            require(any(e.get('replacement_id') == current.id for e in state.events if e['memory_id'] == old_id),
                    'replacement ID missing in timeline')
            expected_events.update([(old_id, 'superseded'), (current.id, 'updated')])
            ids.append(current.id)
        if i < confirmed:
            require(ids == receipts[i]['ids'], f'acknowledged IDs not recovered for batch {i}')
    require(counts == expected_events, 'timeline missing transactions or replayed duplicate events')
    expected_visible = {old_id, *[m.id for m in names.values()]}
    vector = store._get_index(state, USER, SESSION)
    lexical = store._get_lexical_index(state, USER, SESSION)
    require(set(vector.vectors) == set(lexical.lengths) == expected_visible,
            'reconstructed vector/lexical index ID mismatch or partition leak')
    for key in expected_visible:
        require(vector.vectors[key] == state.memories[key].embedding, 'reconstructed vector contents differ')
    for i in range(persisted):
        target = names[(f'Workshop{i}', f'Workshop{i}')]
        for route in ('semantic', 'lexical'):
            result = query(store, target.content, as_of=NOW, snapshot=state, enable_structure=False,
                           enable_semantic=route == 'semantic', enable_lexical=route == 'lexical')
            rows = {m['id']: m for m in result['memories']}
            require(target.id in rows and rows[target.id]['event_time'] == OCCURRED,
                    f'{route} operational retrieval missed known target or event time')
            require(not ({private_id, foreign_id} & rows.keys()), 'out-of-scope query result')
    for instant, value in [('2026-03-01', 'Oldtown'), (NOW, 'Newtown' if persisted else 'Oldtown')]:
        result = query(store, 'City city', entity='City', as_of=instant, snapshot=state,
                       enable_semantic=False, enable_lexical=False)
        require([m['object'] for m in result['memories']] == [value], 'structured as-of lookup inconsistent')
    require(store.snapshot().seq == state.seq, 'inspection wrote access metadata')
    return state_signature(state), dict(persisted_batches=persisted, acknowledged_batches=confirmed,
        unacknowledged_batches_recovered=persisted-confirmed, authoritative_memory_count=len(state.memories),
        vector_index_count=len(vector.vectors), lexical_index_count=len(lexical.lengths),
        ann_backend=vector.backend, recovery_ms=store.recovery_seconds*1000)


def process_trial(root, MemoryStore, point, delay):
    with tempfile.TemporaryDirectory(prefix='memsys-recovery-') as folder:
        work = Path(folder)
        base_seq, base_ids = seed(MemoryStore, work)
        termination = terminate(root, work, point, delay)
        receipts, incomplete_receipts = read_receipts(work)
        wal = work / 'store' / 'wal.jsonl'
        wal_before = wal.stat().st_size if wal.exists() else 0
        with MemoryStore(work / 'store', checkpoint_every=0) as store:
            signature, checks = inspect(store, base_seq, base_ids, receipts, point)
            if point == 'torn_wal_prefix':
                require(wal_before > 0 and wal.stat().st_size == 0, 'real WAL prefix was not truncated')
        with MemoryStore(work / 'store', checkpoint_every=0) as store:
            require(state_signature(store.snapshot()) == signature, 'checkpoint/reopen changed recovered state')
            next_write = store.write(USER, SESSION, 'after_recovery append', kind='episode', now=NOW)
            require(next_write['seq'] == signature[0] + 1, 'post-recovery append sequence gap')
        with MemoryStore(work / 'store', checkpoint_every=0) as store:
            require(next_write['id'] in store.snapshot().memories, 'post-recovery append lost')
        return dict(injection=point, target_delay_ms=delay*1000 if delay is not None else None,
                    passed=True, wal_bytes_before_recovery=wal_before, receipt_partial_lines=incomplete_receipts,
                    receipt_ids=[r['ids'] for r in receipts], **termination, **checks)


def snapshot_trial(MemoryStore):
    with tempfile.TemporaryDirectory(prefix='memsys-snapshot-') as folder:
        work = Path(folder)
        seq, base_ids = seed(MemoryStore, work)
        with MemoryStore(work / 'store', extractor=FixtureExtractor(), checkpoint_every=0) as store:
            paused, resume = threading.Event(), threading.Event()
            before = store.snapshot()
            original_failpoint = store._failpoint
            output = []

            def failpoint(name):
                if name == 'after_wal_fsync':
                    paused.set()
                    require(resume.wait(20), 'reader did not release writer')
                original_failpoint(name)

            def write():
                try:
                    output.append(batch_write(store, 0))
                except Exception as exc:
                    output.append(exc)

            def read(view):
                opts = dict(snapshot=view, as_of=NOW, enable_semantic=False, enable_lexical=False)
                city = query(store, 'City', entity='City', **opts)
                course = query(store, 'Course0', entity='Course0', **opts)
                require(city['snapshot_seq'] == course['snapshot_seq'] == view.seq, 'query snapshot sequence changed')
                return dict(city=[m['object'] for m in city['memories']], course=[m['object'] for m in course['memories']])

            store._failpoint = failpoint
            writer = threading.Thread(target=write)
            writer.start()
            try:
                require(paused.wait(20), 'writer did not reach WAL barrier')
                mid = read(before)
                require(mid == dict(city=['Oldtown'], course=[]), 'old reader observed partially written batch')
            finally:
                resume.set()
                writer.join(25)
            require(not writer.is_alive() and len(output) == 1 and isinstance(output[0], dict),
                    f'writer failed after WAL barrier: {output}')
            after = store.snapshot()
            new = read(after)
            old = read(before)
            require(after.seq == seq + 1, 'batch used more than one sequence')
            require(new == dict(city=['Newtown'], course=['Desk0']) and old == mid, 'snapshot isolation mismatch')
            inspect(store, seq, base_ids, output, 'after_ack')
            return dict(passed=True, old_seq=before.seq, new_seq=after.seq, while_wal_durable=mid,
                        after_publish=new, original_snapshot_after_publish=old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system-dir', type=Path)
    parser.add_argument('--output', type=Path, help='new JSON path; refuses to overwrite')
    parser.add_argument('--random-trials', type=int, default=12)
    parser.add_argument('--seed', type=int, default=20261126)
    parser.add_argument('--worker-dir', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--worker-point', choices=[*FAILPOINTS, 'random'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, MemoryStore, canonical = runtime(args.system_dir)
    if args.worker_dir is not None:
        return worker(MemoryStore, canonical, args.worker_dir, args.worker_point)
    if not args.output or not 0 <= args.random_trials <= 100:
        parser.error('--output is required; --random-trials must be in [0, 100]')
    if args.output.exists():
        parser.error('--output already exists; choose a new path')
    started = time.perf_counter()
    before = source_hashes(root)
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rng = random.Random(args.seed)
    trials = [(point, None) for point in FAILPOINTS]
    trials.extend(('random', rng.choice([0, 0.002, 0.005, 0.012, 0.024, 0.048, 0.080]))
                  for _ in range(args.random_trials))
    rows = []
    for trial, (point, delay) in enumerate(trials, 1):
        try:
            row = process_trial(root, MemoryStore, point, delay)
        except Exception as exc:
            row = dict(injection=point, passed=False, error=f'{type(exc).__name__}: {exc}')
        rows.append(dict(trial=trial, **row))
        print(f'{trial}/{len(trials)} {point}: {"PASS" if row["passed"] else row["error"]}', flush=True)
    try:
        snapshot = snapshot_trial(MemoryStore)
    except Exception as exc:
        snapshot = dict(passed=False, error=f'{type(exc).__name__}: {exc}')
    after = source_hashes(root)
    changed = before != after or runner_hash != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    passed = not changed and snapshot['passed'] and all(r['passed'] for r in rows)
    recovery = [r['recovery_ms'] for r in rows if r['passed']]
    outcome = dict(protocol='atomic_ingest_process_kill_v3', status='completed' if passed else 'failed',
                   completed_at_utc=datetime.now(timezone.utc).isoformat(),
                   environment=dict(os=platform.system(), os_release=platform.release(), machine=platform.machine(),
                                    python=platform.python_version(), vector='lexical_hash_not_semantic', lexical='bm25'),
                   config=dict(seed=args.seed, injected_trials=len(FAILPOINTS), random_trials=args.random_trials,
                               fault_model='external Popen.kill on isolated child process'),
                   source_changed=changed, source_before=before, source_after=after, runner_sha256=runner_hash,
                   rows=rows, snapshot_trial=snapshot,
                   summary=dict(pass_count=len(recovery), failed_count=len(rows)-len(recovery),
                       acknowledged_batch_count=sum(r.get('acknowledged_batches', 0) for r in rows),
                       recovered_unacknowledged_batch_count=sum(r.get('unacknowledged_batches_recovered', 0) for r in rows),
                       recovery_ms_min=min(recovery, default=None), recovery_ms_max=max(recovery, default=None),
                       recovery_ms_median=statistics.median(recovery) if recovery else None,
                       run_seconds=time.perf_counter()-started))
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(outcome, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(json.dumps(outcome['summary'], indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
