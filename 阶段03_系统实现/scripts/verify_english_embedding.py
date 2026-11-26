"""Load pinned English encoder and save actual toy smoke results."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from memory_system.vector import TransformersEmbedding, cosine

tick = time.perf_counter()
path = ROOT/'models/bge-small-en-v1.5'
model = TransformersEmbedding(path, threads=4,
    query_prefix='Represent this sentence for searching relevant passages: ')
load_seconds = time.perf_counter()-tick
documents = [
    'I am allergic to peanuts and cannot eat food containing them.',
    'I usually cycle to the university rather than take a bus.',
    'Professor Smith teaches my database course this semester.',
    'I prefer to study in a quiet library.',
]
questions = [
    'Which food must the user avoid for health reasons?',
    'What is the usual means of transportation to campus?',
    'Who is the instructor of the data management class?',
    'What kind of learning environment does the user like?',
]
vectors = model.encode_many(documents)
queries = model.encode_many(questions,query=True)
assert all(abs(math.sqrt(cosine(v,v))-1)<1e-5 for v in vectors+queries)
rows=[]
for expected,(question,query) in enumerate(zip(questions,queries)):
    scores=[cosine(query,doc) for doc in vectors]
    ranked=sorted(range(len(documents)),key=lambda i:(-scores[i],i))
    rows.append(dict(question=question,expected=expected,ranking=ranked,scores=scores,top1_correct=ranked[0]==expected))
result=dict(at_utc=datetime.now(timezone.utc).isoformat(),scope='toy_load_smoke_not_public_QA_benchmark',
    repo='BAAI/bge-small-en-v1.5',revision='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a',
    model=model.name,dimensions=model.dimensions,query_prefix=model.query_prefix,
    load_seconds=load_seconds,documents=documents,queries=rows,
    top1_correct=sum(row['top1_correct'] for row in rows),total=len(rows),
    weight_sha256=hashlib.sha256((path/'model.safetensors').read_bytes()).hexdigest(),
    vector_source_sha256=hashlib.sha256((ROOT/'memory_system/vector.py').read_bytes()).hexdigest())
out=ROOT/'验证结果/英文模型加载验证.json'
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in {'documents','queries'}},ensure_ascii=False,indent=2),flush=True)
