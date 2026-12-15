from random import Random
from types import SimpleNamespace

import pytest

from memory_system import MemoryStore
from memory_system.temporal import ValidityIndex


def test_interval_postings_match_independent_oracle():
    rng = Random(9026)
    partition_users = ('u', 'v', 'absent')
    partition_sessions = ('', 'private', 'other', 'absent')
    states = ('active', 'superseded', 'archived', 'pending')
    records = []
    for n in range(144):
        start = rng.randint(-8, 8)
        end = rng.choice((None, start + rng.randint(0, 10)))
        records.append(SimpleNamespace(id=n, user_id=rng.choice(partition_users[:2]),
                                      session_id=rng.choice(partition_sessions[:3]),
                                      shared=rng.choice((False, True)), status=rng.choice(states),
                                      valid_from=start, valid_to=end))
    index = ValidityIndex(records)
    for user in partition_users:
        for session in partition_sessions:
            for instant in (-20, -8, -3, -0.5, 0, 1, 5, 8, 20):
                for historical, include_archived in ((False, False), (True, False), (False, True), (True, True)):
                    status = {'active'}
                    if historical:
                        status.add('superseded')
                    if include_archived:
                        status.add('archived')
                    expected = {m.id for m in records if m.user_id == user
                                and (m.shared or m.session_id == session) and m.status in status
                                and m.valid_from <= instant and (m.valid_to is None or instant < m.valid_to)}
                    actual = list(index.visible_ids(user, session, instant,
                                                   historical=historical, include_archived=include_archived))
                    assert len(actual) == len(expected)
                    assert set(actual) == expected


def matching_queries(store, session='mine', **options):
    params = dict(now=10, token_budget=10000, record_access=False, **options)
    indexed = store.query('u', session, 'campus city East West room', **params)
    scanned = store.query('u', session, 'campus city East West room', temporal_backend='scan', **params)
    assert indexed['temporal']['backend'] == 'indexed'
    assert scanned['temporal']['backend'] == 'scan'
    assert indexed['temporal']['eligible_records'] == scanned['temporal']['eligible_records']
    metrics = {'temporal', 'latency_ms'}
    assert {k: v for k, v in indexed.items() if k not in metrics} == {
        k: v for k, v in scanned.items() if k not in metrics}
    return {row['id'] for row in indexed['memories']}


def test_query_equivalence_at_epoch_and_partition_boundaries(tmp_path):
    with MemoryStore(tmp_path, clock=lambda: 4) as store:
        def put(session, text, *, user='u', **options):
            return store.write(user, session, text, now=-8, **options)['id']

        old = put('mine', 'campus East city', subject='campus', predicate='city', object='East', valid_from=-8)
        before = store.snapshot(include_archived=False)
        replacement = put('mine', 'campus West city', subject='campus', predicate='city', object='West',
                          correction=True, valid_from=0)
        shared = put('other', 'campus room shared', shared=True, valid_from=0)
        put('other', 'campus room private', valid_from=-8)
        put('mine', 'campus room foreign', user='v', shared=True, valid_from=-8)
        put('mine', 'campus room pending', uncertain=True, valid_from=-8)
        # Give this episode an occurrence outside its eligibility interval.
        epoch = put('mine', 'campus room temporary', kind='episode', event_time=9, valid_from=-4, valid_to=0)

        assert matching_queries(store, as_of=-4) == {old, epoch}
        assert matching_queries(store, as_of=0) == {replacement, shared}
        assert matching_queries(store, as_of=-4, session='unrelated') == set()
        assert matching_queries(store, as_of=0, session='unrelated') == {shared}
        assert matching_queries(store, as_of=3, snapshot=before) == {old}
        assert matching_queries(store) == {replacement, shared}
    with MemoryStore(tmp_path) as reopened:
        assert matching_queries(reopened, as_of=-4) == {old, epoch}
        assert matching_queries(reopened, as_of=0) == {replacement, shared}


def test_archive_restore_delete_and_old_snapshot(tmp_path):
    with MemoryStore(tmp_path) as store:
        mid = store.write('u', 'mine', 'campus room', valid_from=-1, valid_to=8, now=0)['id']
        store.maintain('u', 'mine', max_active=0, now=1)
        archived_view = store.snapshot()
        assert matching_queries(store, as_of=1) == set()
        assert matching_queries(store, as_of=1, include_archived=True) == {mid}
        assert matching_queries(store, as_of=8, include_archived=True) == set()
        store.restore(mid, 'u', 'mine', now=2)
        assert matching_queries(store, as_of=1) == {mid}
        store.delete(mid, 'u', 'mine')
        assert matching_queries(store, as_of=1, include_archived=True) == set()
        assert matching_queries(store, as_of=1, snapshot=archived_view, include_archived=True) == {mid}


def test_reuse_temporal_index_without_reusing_access_metadata(tmp_path):
    with MemoryStore(tmp_path) as store:
        mid = store.write('u', 'mine', 'campus room', valid_from=0, now=0)['id']
        view = store.snapshot(include_archived=False)
        index = store._get_temporal_index(view)
        store.query('u', 'mine', 'campus room', as_of=0, now=0, token_budget=3000)
        new_view = store.snapshot(include_archived=False)
        assert new_view.seq == view.seq + 1 and new_view.index_version == view.index_version
        assert store._get_temporal_index(new_view) is index
        args = ('u', 'mine', 0, True, False, 'indexed')
        assert store._eligible_records(view, *args)[mid].access_count == 0
        assert store._eligible_records(new_view, *args)[mid].access_count == 1
        with pytest.raises(ValueError, match='temporal_backend'):
            store.query('u', 'mine', 'campus room', temporal_backend='unknown')


@pytest.mark.parametrize("backend", ["lsh", "hnsw"])
def test_full_view_and_scoped_fallback_match_scan(tmp_path, backend):
    if backend == "hnsw":
        pytest.importorskip("faiss")
    with MemoryStore(tmp_path, ann_backend=backend) as s:
        private = s.write("u","mine","campus East", now=1, valid_to=20)["id"]
        shared = s.write("u","else","campus West", now=2, shared=True)["id"]
        view = s.snapshot()
        assert matching_queries(s) == {private, shared}
        s.query("u","mine","campus",now=11,token_budget=10000)
        assert matching_queries(s,as_of=20) == {shared}
        assert matching_queries(s,session="else") == {shared}
        s.write("v","mine","campus secret",now=1,shared=True)
        assert matching_queries(s) == {private, shared}
        assert matching_queries(s,snapshot=view) == {private,shared}
        assert matching_queries(s,as_of=0) == set()


def test_indexes_use_snapshot_identity_not_numeric_version(tmp_path):
    with MemoryStore(tmp_path / 'one') as a, MemoryStore(tmp_path / 'two') as b:
        east = a.write('u', 'mine', 'campus East', valid_from=0, now=0)['id']
        west = b.write('u', 'mine', 'campus West', valid_from=0, now=0)['id']
        current = a.snapshot()
        foreign = b.snapshot()
        assert current.index_version == foreign.index_version
        assert matching_queries(a, as_of=0) == {east}
        assert matching_queries(a, as_of=0, snapshot=foreign) == {west}
        assert matching_queries(a, as_of=0) == {east}
