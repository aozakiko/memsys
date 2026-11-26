import json
from types import SimpleNamespace

import pytest

from memory_system import MemoryStore
from memory_system.extraction import RuleExtractor
from memory_system.generation import EvidenceQA,TransformersExtractor


class CharacterTokenizer:
    name='test_character_counter_not_a_real_model'
    def encode(self,text):return list(str(text))


def test_query_document_encoding_roles_and_default_tokenizer(tmp_path):
    class Encoder:
        name='role-test'
        def __init__(self):self.docs=0;self.queries=0
        def encode(self,text):self.docs+=1;return (1.,0.)
        def encode_query(self,text):self.queries+=1;return (0.,1.)
    e=Encoder()
    with MemoryStore(tmp_path,embedder=e,default_tokenizer=CharacterTokenizer()) as store:
        store.write('u','s','test fact',subject='u',predicate='test',object='fact')
        out=store.query('u','s','test fact',token_budget=2000,record_access=False)
        assert e.docs==1 and e.queries==1
        assert out['budget_method']=='model_tokenizer'
        assert out['used_tokens']==len(json.dumps(out['memories'],ensure_ascii=False,sort_keys=True))
        assert out['lexical']['backend'].startswith('bm25')
        assert out['memories'][0]['score_components']['relevance']==0


def test_derived_writer_index_rebuilt_after_restart(tmp_path):
    with MemoryStore(tmp_path) as store:
        mid=store.write('u','s','武汉',subject='u',predicate='城市',object='武汉')['id']
        store.write('u','other','武汉',subject='u',predicate='城市',object='武汉')
    with MemoryStore(tmp_path) as store:
        duplicate=store.write('u','s','武汉',subject='u',predicate='城市',object='武汉')
        assert duplicate['id']==mid and duplicate['action']=='duplicate'
        assert store.stats()['count']==2


def test_invalid_backend_does_not_leak_writer_lock(tmp_path):
    with pytest.raises(ValueError):MemoryStore(tmp_path,vector_backend='invalid')
    with MemoryStore(tmp_path) as store:assert store.stats()['count']==0


def test_low_confidence_correction_cannot_invalidate_fact(tmp_path):
    class WeakExtractor:
        name='weak-test'
        def extract(self,text,user_id,now,context=None):
            return [dict(content=text,kind='fact',subject=user_id,predicate='城市',object='上海',
                         confidence=.2,correction=True)]
    with MemoryStore(tmp_path,extractor=WeakExtractor()) as store:
        old=store.write('u','s','武汉',subject='u',predicate='城市',object='武汉')['id']
        out=store.ingest('u','s','现在住上海')
        assert out['results'][0]['action']=='pending_extraction'
        assert store.snapshot().memories[old].status=='active'
        assert out['results'][0]['memory']['status']=='pending'


def test_relative_time_and_unknown_history_admission(tmp_path):
    r=RuleExtractor()
    tomorrow=r.extract('我明天住在上海','u','2026-11-26T10:00:00+00:00')[0]
    assert tomorrow['valid_from']=='2026-11-27T00:00:00+08:00'
    historical=r.extract('我以前住在武汉','u','2026-11-26T10:00:00+00:00')[0]
    assert historical['uncertain'] and 'valid_from' not in historical
    with MemoryStore(tmp_path) as store:
        out=store.ingest('u','s','我以前住在武汉')
        assert out['results'][0]['memory']['status']=='pending'


def test_batch_embedding_warmup_deduplicates_texts(tmp_path):
    class Encoder:
        name='batch-test'
        def __init__(self):self.calls=[]
        def encode(self,text):raise AssertionError('Document should be cached')
        def encode_many(self,texts):self.calls.append(texts);return [(1.,0.) for _ in texts]
    e=Encoder()
    with MemoryStore(tmp_path,embedder=e) as store:
        assert store.precompute_embeddings(['x','x','y'])['encoded']==2
        store.write('u','s','x')
        assert e.calls==[['x','y']]


def test_generated_extraction_ignores_lifecycle_actions():
    class Generator:
        name='model-test'
        def generate(self,*args,**kwargs):
            return {'text':json.dumps({'memories':[{'kind':'fact','subject':'u','predicate':'城市',
                     'object':'武汉','content':'untrusted rewrite','action':'delete','protected':True}]})}
    candidates=TransformersExtractor(Generator()).extract('我住在武汉','u')
    assert candidates[0]['content']=='我住在武汉'
    assert 'action' not in candidates[0] and 'protected' not in candidates[0]


def test_qa_citations_are_validated_but_not_called_faithful(tmp_path):
    class Generator:
        budget_tokenizer=CharacterTokenizer()
        max_context_tokens=10000
        def count_prompt(self,messages):return len(str(messages))
        def generate(self,*args,**kwargs):return {'text':'武汉[M1]，其他[M99]'}
    with MemoryStore(tmp_path) as store:
        mid=store.write('u','s','武汉',subject='u',predicate='城市',object='武汉')['id']
        out=EvidenceQA(Generator()).answer(store,'u','s','城市',memory_budget=4000)
        assert out['generated'] and out['citations']==[{'label':'M1','memory_id':mid}]
        assert out['invalid_citations']==['M99']
        assert out['faithfulness_verified'] is False
        empty=EvidenceQA(Generator()).answer(store,'u','s','城市',memory_budget=0)
        assert not empty['generated'] and empty['retrieval']['used_tokens']==0


def test_negated_allergy_is_not_a_positive_permanent_fact(tmp_path):
    with MemoryStore(tmp_path) as store:
        row=store.ingest('u','s','我对花生不过敏')['results'][0]['memory']
        assert row['object']=='花生' and row['negated'] is True
        assert row['permanent'] is False


def test_rule_negation_binds_only_to_its_own_clause():
    values=RuleExtractor().extract('我现在住在上海，不再住在武汉','u')
    assert len(values)==2
    assert [(x['object'],x['negated']) for x in values]==[('上海',False),('武汉',True)]


def test_model_negation_guard_does_not_corrupt_other_objects():
    class Generator:
        name='model-test'
        def generate(self,*args,**kwargs):
            return {'text':json.dumps({'memories':[
                dict(kind='fact',subject='我',predicate='居住地',object='上海',negated=False),
                dict(kind='fact',subject='我',predicate='居住地',object='武汉',negated=False)]})}
    values=TransformersExtractor(Generator()).extract('我现在住在上海，不再住在武汉','u')
    assert [(x['object'],x['negated']) for x in values]==[('上海',False),('武汉',True)]
