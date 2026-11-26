"""Independent behavior review. Writes only isolated temporary test stores and this folder."""
from pathlib import Path
import hashlib,json,os,platform,subprocess,sys,tempfile,time,traceback
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(next(ROOT.glob('*03*'))))
from memory_system.store import MemoryStore,StorageCorruption
from memory_system.vector import HashEmbedding,LSHIndex

def release_without_checkpoint(store):
    store._lock.close()
    store._closed=True

def query(store,text='alpha',**kwargs):
    return store.query('u','s',text,token_budget=10000,record_access=False,as_of=300,now=300,**kwargs)

def crash_child(path,point):
    store=MemoryStore(path,checkpoint_every=0)
    store.write('u','s','acknowledged baseline',predicate='baseline',now=100)
    os.environ['MEMORY_SYSTEM_CRASH_AT']=point
    if point.startswith('checkpoint_'):store.checkpoint()
    else:store.write('u','s','inflight operation',predicate='next',now=101)
    raise RuntimeError('Expected configured process termination did not happen')

def main():
    run_started=datetime.now(timezone.utc).isoformat()
    source_root=next(ROOT.glob('*03*'))/'memory_system'
    source_hashes={str(p.relative_to(ROOT)).replace('\\','/'):
                   hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (source_root/'store.py',source_root/'vector.py',source_root/'extraction.py')}
    script_path=Path(__file__).resolve()
    script_hash=hashlib.sha256(script_path.read_bytes()).hexdigest()
    checks=[]
    def check(name,fn):
        try:
            detail=fn()
            checks.append({'name':name,'status':'PASS','detail':detail})
        except Exception as exc:
            checks.append({'name':name,'status':'FAIL','error':str(exc),'traceback':traceback.format_exc()})
    with tempfile.TemporaryDirectory(prefix='independent_memory_review_') as temp:
        base=Path(temp)
        def dedup_expired():
            with MemoryStore(base/'expired',checkpoint_every=0) as s:
                a=s.write('u','s','alpha',predicate='course',object='db',valid_from=100,valid_to=200,now=100)
                b=s.write('u','s','alpha',predicate='course',object='db',now=300)
                assert b['action']=='inserted',b['action']
                assert b['id'] in [m['id'] for m in query(s)['memories']]
                assert s.snapshot().memories[a['id']].valid_from==100
                return 'Expired repeated fact creates a new valid interval; historical start is unchanged.'
        check('expired_fact_dedup',dedup_expired)

        def semantic_dedup_negation():
            with MemoryStore(base/'semantic_negation',checkpoint_every=0) as s:
                old=s.write('u','s','same supplied evidence',predicate='city',object='Wuhan',now=100)
                new=s.write('u','s','same supplied evidence',predicate='city',object='Wuhan',
                            negated=True,semantic_dedup=True,correction=True,now=200)
                assert new['action']!='duplicate',new['action']
                assert new['memory']['negated'] is True
                assert s.snapshot().memories[old['id']].status=='superseded'
            return 'Approximate deduplication cannot merge an explicit negation into a positive fact.'
        check('semantic_dedup_preserves_negation',semantic_dedup_negation)

        def complete_tail():
            path=base/'complete_tail';s=MemoryStore(path,checkpoint_every=0)
            s.write('u','s','alpha',predicate='a',now=100);release_without_checkpoint(s)
            wal=path/'wal.jsonl';wal.write_bytes(wal.read_bytes().rstrip(b'\n'))
            s=MemoryStore(path,checkpoint_every=0);s.write('u','s','beta',predicate='b',now=101);release_without_checkpoint(s)
            with MemoryStore(path,checkpoint_every=0) as reopened:
                assert len(reopened.list_memories('u','s'))==2
            return 'Valid final JSON without newline survives recovery, append, and second recovery.'
        check('valid_tail_missing_newline',complete_tail)

        def torn_tail():
            path=base/'torn_tail';s=MemoryStore(path,checkpoint_every=0)
            s.write('u','s','alpha',now=100);release_without_checkpoint(s)
            with (path/'wal.jsonl').open('ab') as f:f.write(b'{"payload":')
            with MemoryStore(path,checkpoint_every=0) as reopened:assert len(reopened.list_memories('u','s'))==1
            return 'Incomplete trailing JSON is truncated; prior committed item remains.'
        check('partial_tail_tolerated',torn_tail)

        def corrupt_interior():
            path=base/'corrupt';s=MemoryStore(path,checkpoint_every=0)
            s.write('u','s','alpha',now=100);release_without_checkpoint(s)
            p=path/'wal.jsonl';p.write_bytes(b'not-json\n'+p.read_bytes())
            try:MemoryStore(path,checkpoint_every=0)
            except StorageCorruption:return 'Interior corruption fails closed.'
            raise AssertionError('Malformed middle record was silently accepted')
        check('interior_corruption_rejected',corrupt_interior)

        def archived_snapshot():
            with MemoryStore(base/'archive_snapshot',checkpoint_every=0) as s:
                item=s.write('u','s','alpha archive evidence',now=100)
                s.maintain('u','s',max_active=0,enable_time=False,now=101)
                snap=s.snapshot();s.delete(item['id'],'u','s')
                result=query(s,'alpha',snapshot=snap,include_archived=True)
                assert item['id'] in [m['id'] for m in result['memories']]
                assert s.list_memories('u','s')==[]
            return 'An old immutable snapshot reads archived evidence after current-state deletion.'
        check('archived_snapshot_survives_delete',archived_snapshot)

        def graph_isolation():
            with MemoryStore(base/'graph',checkpoint_every=0) as s:
                one=s.write('u','s','edgeA',subject='Alice',predicate='knows',object='Bob',now=100)
                two=s.write('u','s','edgeB',subject='Bob',predicate='course',object='DB',now=100)
                s.write('u','other','private leak',subject='Bob',predicate='secret',object='SecretA',now=100)
                s.write('other','s','user leak',subject='Bob',predicate='secret',object='SecretB',now=100)
                result=query(s,'Alice',entity='Alice',hops=2,enable_semantic=False,enable_lexical=False)
                ids={m['id'] for m in result['memories']}
                assert ids=={one['id'],two['id']},ids
            return 'Two-hop expansion works and excludes different users/private sessions.'
        check('two_hop_graph_scope',graph_isolation)

        def old_snapshot():
            with MemoryStore(base/'old_snapshot',checkpoint_every=0) as s:
                old=s.write('u','s','alpha old',predicate='city',object='Wuhan',now=100)
                snapshot=s.snapshot()
                new=s.write('u','s','now alpha new',predicate='city',object='Shanghai',correction=True,now=200)
                result=query(s,snapshot=snapshot)
                assert {m['id'] for m in result['memories']}=={old['id']}
            return 'Captured state uses original data and index generation after a later update.'
        check('snapshot_data_and_index_version',old_snapshot)

        def protected():
            with MemoryStore(base/'protected',checkpoint_every=0) as s:
                item=s.write('u','s','alpha protected',protected=True,now=100)
                result=s.maintain('u','s',max_active=0,now=300,half_life_days=0,idle_days=0)
                assert result['unsatisfied_budget']==1
                assert s.snapshot().memories[item['id']].status=='active'
            return 'Protected item is retained and unsatisfied capacity is explicitly reported.'
        check('protected_capacity_reported',protected)

        def status_restored():
            with MemoryStore(base/'restore_status',checkpoint_every=0) as s:
                old=s.write('u','s','alpha old',predicate='city',object='Wuhan',now=100)
                new=s.write('u','s','alpha now new',predicate='city',object='Shanghai',correction=True,now=200)
                s.maintain('u','s',enable_time=False,enable_capacity=False,now=201)
                assert s.snapshot().memories[old['id']].status=='archived'
                restored=s.restore(old['id'],'u','s',now=202)
                assert restored['memory']['status']=='superseded'
                assert old['id'] not in {m['id'] for m in query(s)['memories']}
            return 'Restoring an archived superseded record does not resurrect it as current.'
        check('archive_original_status_preserved',status_restored)

        def archived_current_conflict():
            with MemoryStore(base/'restore_conflict',checkpoint_every=0) as s:
                old=s.write('u','s','alpha old',predicate='city',object='Wuhan',now=100)
                s.maintain('u','s',max_active=0,enable_time=False,now=101)
                new=s.write('u','s','alpha now new',predicate='city',object='Shanghai',correction=True,now=200)
                s.restore(old['id'],'u','s',now=300)
                result=query(s,'alpha',enable_semantic=False)
                current=[m for m in result['memories'] if m['predicate']=='city']
                assert {m['id'] for m in current}=={new['id']},[(m['object'],m['status'],m['valid_to']) for m in current]
            return 'Restoring an older archived fact cannot resurrect a conflicting current fact.'
        check('restore_reconciles_current_conflict',archived_current_conflict)

        def archived_vector_only():
            with MemoryStore(base/'archive_vector',checkpoint_every=0) as s:
                old=s.write('u','s','alpha archive evidence',predicate='archive',now=100)
                s.maintain('u','s',max_active=0,enable_time=False,now=101)
                result=query(s,'alpha archive evidence',include_archived=True,enable_lexical=False,enable_structure=False)
                assert old['id'] in {m['id'] for m in result['memories']}
            return 'Explicit archived semantic-route search includes archived original representations.'
        check('archived_vector_only_search',archived_vector_only)

        def ann_reporting():
            with MemoryStore(base/'ann',checkpoint_every=0) as s:
                s.write('u','s','alpha beta',now=100)
                result=query(s,'alpha beta',exact_fallback=False)
                assert result['embedding_backend']=='lexical_hash_not_semantic'
                assert result['ann']['exact_fallback'] is False
                assert result['budget_method']=='conservative_utf8_bytes_not_model_tokens'
            return 'Offline hash representation, ANN fallback and non-model byte budget are honestly labelled.'
        check('ann_and_embedding_labels',ann_reporting)

        for point in ['after_wal_fsync','after_segment_fsync','after_publish','checkpoint_before_replace','checkpoint_after_replace']:
            def crash(p=point):
                path=base/p
                process=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--crash',str(path),p],capture_output=True,text=True,timeout=30)
                assert process.returncode==77,(process.returncode,process.stderr)
                with MemoryStore(path,checkpoint_every=0) as reopened:
                    records=reopened.list_memories('u','s')
                    assert any(m['predicate']=='baseline' for m in records)
                    ids=[m['id'] for m in records];assert len(ids)==len(set(ids))
                return 'Acknowledged baseline survived real process exit; incomplete/unacknowledged commit may also be durable.'
            check('process_crash_'+point,crash)

        def io_failure():
            path=base/'io_failure';s=MemoryStore(path,checkpoint_every=0);original=s._append
            def fail_segment(p,value):
                if p.parent.name=='segments':raise OSError('independent injected segment I/O error')
                return original(p,value)
            s._append=fail_segment
            try:s.write('u','s','alpha uncertain',predicate='first',now=100)
            except OSError:pass
            s._append=original
            try:s.write('u','s','beta next',predicate='next',now=101)
            except Exception:pass  # Correct implementation may poison the writer and require reopen.
            release_without_checkpoint(s)
            with MemoryStore(path,checkpoint_every=0) as reopened:
                assert len(reopened.list_memories('u','s'))>=1
            return 'An uncertain I/O failure does not let subsequent writes corrupt transaction sequence.'
        check('uncertain_commit_io_failure',io_failure)

    report={'reviewed_on':'2026-11-26','started_at_utc':run_started,
            'scope':'independent isolated mechanism tests; not semantic QA or full benchmark results',
            'source_sha256':source_hashes,'review_script_sha256':script_hash,
            'environment':{'python':sys.version,'python_executable':sys.executable,
                           'platform':platform.platform(),'os_name':os.name,
                           'machine':platform.machine(),'processor':platform.processor()},
            'passed':sum(c['status']=='PASS' for c in checks),'failed':sum(c['status']=='FAIL' for c in checks),'checks':checks}
    output=Path(__file__).resolve().parents[1]/'验证结果'/'兼容性19项_v2.json'
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--crash':crash_child(Path(sys.argv[2]),sys.argv[3])
    else:main()
