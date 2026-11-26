"""Independent structural checks; mock generator does not assess model quality."""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import hashlib
import json
import platform
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from memory_system import MemoryStore
from memory_system.extraction import RuleExtractor
from memory_system.generation import EvidenceQA, TransformersExtractor

NOW='2026-11-26T10:00:00+00:00'
checks=[]


def check(name,fn):
    try:
        detail=fn()
        checks.append(dict(name=name,status='PASS',detail=detail))
    except Exception as exc:
        checks.append(dict(name=name,status='FAIL',detail=repr(exc)))


def writer_lookup_consistent():
    with tempfile.TemporaryDirectory(prefix='bishe-v2-lookup-') as temp:
        with MemoryStore(temp) as store:
            a=store.write('u','s','武汉',subject='u',predicate='城市',object='武汉',now=NOW)['id']
            foreign=store.write('other','s','武汉',subject='u',predicate='城市',object='武汉',now=NOW)['id']
            private=store.write('u','other','武汉',subject='u',predicate='城市',object='武汉',now=NOW)['id']
            shared=store.write('u','s','武汉',subject='u',predicate='城市',object='武汉',shared=True,now=NOW)['id']
            again=store.write('u','third','武汉',subject='u',predicate='城市',object='武汉',shared=True,now=NOW)
            assert again['id']==shared
            assert len({a,foreign,private,shared})==4
            store.write('u','s','现在上海',subject='u',predicate='城市',object='上海',now='2026-11-27T10:00:00+00:00')
            store.maintain('u','s',max_active=0,enable_time=False)
            store.delete(private,'u','other')
        with MemoryStore(temp) as store:
            expected=defaultdict(set)
            for memory in store.snapshot().memories.values():expected[store._write_key(memory)].add(memory.id)
            actual={key:ids for key,ids in store._write_lookup.items() if ids}
            assert actual==dict(expected)
            assert store.snapshot().memories[foreign].status=='active'
            assert store.snapshot().memories[shared].status=='active'
    return 'Derived writer keys match authoritative records after archive/delete/restart; user/private/shared partitions remain distinct.'


def uncertain_cannot_close_current():
    with tempfile.TemporaryDirectory(prefix='bishe-v2-pending-') as temp:
        with MemoryStore(temp) as store:
            old=store.write('u','s','现在住上海',subject='u',predicate='居住城市',object='上海',now=NOW)['id']
            result=store.ingest('u','s','我以前住在武汉',now=NOW)
            assert result['results'][0]['memory']['status']=='pending'
            assert store.snapshot().memories[old].status=='active'
    return 'Unknown historical interval becomes pending; current fact remains active.'


def relative_time_boundary():
    r=RuleExtractor()
    candidate=r.extract('我明天住在上海','u','2026-11-26T18:30:00+00:00')[0]
    assert candidate['valid_from']=='2026-11-28T00:00:00+08:00'
    return candidate


def allergy_negation_guard():
    candidate=RuleExtractor().extract('我对花生不过敏','u',NOW)[0]
    assert candidate.get('uncertain') or (candidate.get('object')=='花生' and candidate.get('negated') is True), candidate
    return candidate


def clause_polarity_guard():
    candidates=RuleExtractor().extract('我现在住在上海，不再住在武汉','u',NOW)
    assert all(c.get('uncertain') or c.get('object')!='上海' or not c.get('negated') for c in candidates),candidates
    return candidates


def neural_clause_polarity_guard():
    class Generator:
        name='independent_mock_correct_fields_not_a_model_quality_test'
        def generate(self,*args,**kwargs):
            return dict(text=json.dumps(dict(memories=[
                dict(kind='fact',subject='u',predicate='居住城市',object='上海',negated=False,confidence=.9),
                dict(kind='fact',subject='u',predicate='居住城市',object='武汉',negated=True,confidence=.9),
            ]),ensure_ascii=False))
    candidates=TransformersExtractor(Generator()).extract('我现在住在上海，不再住在武汉','u',NOW)
    assert all(c.get('uncertain') or c['object']!='上海' or c.get('negated') is False for c in candidates),candidates
    return candidates


def qa_scope_and_budget_guard():
    class Counter:
        def encode(self,text):return list(str(text))
    class Generator:
        budget_tokenizer=Counter()
        max_context_tokens=1200
        def __init__(self):self.calls=0
        def count_prompt(self,messages):return len(json.dumps(messages,ensure_ascii=False))
        def generate(self,messages,**kwargs):
            self.calls+=1
            assert 'foreign-private-token' not in str(messages)
            assert self.count_prompt(messages)+kwargs['max_new_tokens']<=self.max_context_tokens
            return dict(text='根据当前记忆无法确定')
    with tempfile.TemporaryDirectory(prefix='bishe-v2-qa-') as temp:
        with MemoryStore(temp) as store:
            store.write('other','s','foreign-private-token',now=NOW)
            store.write('u','private','foreign-private-token',now=NOW)
            store.write('u','s','我住武汉',subject='u',predicate='城市',object='武汉',now=NOW)
            generator=Generator()
            out=EvidenceQA(generator).answer(store,'u','s','城市',memory_budget=3000,max_new_tokens=80)
            assert out['generated'] and generator.calls==1
            out=EvidenceQA(generator).answer(store,'u','s','x'*1300,memory_budget=3000,max_new_tokens=80)
            assert not out['generated'] and generator.calls==1
    return 'Only accessible evidence enters generation; overflowing chat prompt abstains without generation.'


for name,fn in [
    ('writer_lookup_lifecycle_partition_restart',writer_lookup_consistent),
    ('uncertain_history_cannot_override',uncertain_cannot_close_current),
    ('relative_time_asia_shanghai_boundary',relative_time_boundary),
    ('rule_allergy_explicit_negation',allergy_negation_guard),
    ('rule_clause_local_polarity',clause_polarity_guard),
    ('neural_extractor_preserves_candidate_polarity',neural_clause_polarity_guard),
    ('qa_scope_and_full_prompt_budget',qa_scope_and_budget_guard),
]:check(name,fn)
paths=[ROOT/'memory_system'/f for f in ['store.py','generation.py','extraction.py']]
result=dict(at_utc=datetime.now(timezone.utc).isoformat(),scope='independent_structural_mock_checks_not_neural_quality',
    environment=dict(python=sys.version,platform=platform.platform()),checks=checks,
    review_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    passed=sum(c['status']=='PASS' for c in checks),failed=sum(c['status']=='FAIL' for c in checks),
    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
out=ROOT/'验证结果/独立v2审查.json'
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
