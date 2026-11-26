"""Actual local model/retrieval smoke validation, not a public QA benchmark."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from memory_system.vector import HashEmbedding, LSHIndex, TransformersEmbedding, cosine
from memory_system.tokenization import HuggingFaceTokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    model_path = ROOT / 'models/bge-small-zh-v1.5'
    tick = time.perf_counter()
    model = TransformersEmbedding(model_path, threads=4)
    load_seconds = time.perf_counter()-tick
    documents = [
        '我对花生过敏，吃了会起疹子。',
        '我倾向于在图书馆安静地自习。',
        '本学期数据库课程的授课老师是李明。',
        '我每天骑自行车去学校。',
        '下周二下午三点在东楼参加论文讨论。',
        '我的毕业设计研究智能体长期记忆。',
        '我的笔记本电脑只有16GB内存。',
        '我更喜欢清淡口味，不爱吃太辣。',
    ]
    questions = [
        '用户有哪些食物禁忌？',
        '他偏爱在什么环境学习？',
        '谁负责教授这门数据管理课？',
        '用户通常采用哪种方式通勤？',
        '学术交流安排在什么时候？',
        '他的本科项目研究方向是什么？',
        '这台便携计算机的运行内存有多大？',
        '用户在饮食口味上有什么偏好？',
    ]
    tick = time.perf_counter()
    neural_docs = model.encode_many(documents)
    neural_queries = model.encode_many(questions, query=True)
    encode_seconds = time.perf_counter()-tick
    hashing = HashEmbedding()
    hash_docs = [hashing.encode(x) for x in documents]
    rows = []
    for i, question in enumerate(questions):
        neural_scores = [cosine(neural_queries[i],x) for x in neural_docs]
        hashed_scores = [cosine(hashing.encode(question),x) for x in hash_docs]
        ranked = sorted(range(len(documents)),key=lambda j:(-neural_scores[j],j))
        hashed_ranked = sorted(range(len(documents)),key=lambda j:(-hashed_scores[j],j))
        rows.append(dict(question=question,expected_document=i,neural_ranking=ranked,
                         neural_scores=neural_scores,hash_ranking=hashed_ranked,
                         neural_top1_correct=ranked[0]==i,hash_top1_correct=hashed_ranked[0]==i))
    norms = [math.sqrt(cosine(x,x)) for x in neural_docs+neural_queries]
    assert all(math.isfinite(v) for vec in neural_docs+neural_queries for v in vec)
    assert all(abs(x-1)<1e-5 for x in norms)
    local_tokenizer = HuggingFaceTokenizer(model_path)
    token_texts = [questions[0], json.dumps({'content':documents[0],'score':0.35},ensure_ascii=False), 'CS101 16GB 😀']
    assert all(local_tokenizer.encode(text)==model.tokenizer.encode(text,add_special_tokens=False) for text in token_texts)

    # Controlled compute-path comparison, not service throughput measurement.
    vectors = {str(i):hashing.encode(f'学生{i}的记忆项目记录，课程CS{i%23}') for i in range(1000)}
    timings = []
    reference = None
    for use_numpy in (False, True):
        tick = time.perf_counter(); index = LSHIndex(vectors,use_numpy=use_numpy)
        build_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        found = [index.search(hashing.encode(f'学生{i}课程'),set(vectors),count=40) for i in range(10)]
        query_seconds = time.perf_counter()-tick
        if reference is None:
            reference = found
        else:
            for (expected,_),(actual,_) in zip(reference,found):
                assert [x[0] for x in expected]==[x[0] for x in actual]
                assert max(abs(x[1]-y[1]) for x,y in zip(expected,actual))<1e-12
        timings.append(dict(backend=index.backend,records=1000,queries=10,build_seconds=build_seconds,
                            total_query_seconds=query_seconds,mean_query_ms=query_seconds*100))
    import torch, transformers
    result = dict(at_utc=datetime.now(timezone.utc).isoformat(),scope='toy_retrieval_smoke_not_public_or_QA_benchmark',
                  environment=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
                                   transformers=transformers.__version__,torch_threads=torch.get_num_threads(),device='cpu'),
                  neural_model=dict(name=model.name,dimensions=model.dimensions,max_length=model.max_length,
                                    query_prefix=model.query_prefix,pooling='CLS',normalization='L2',load_seconds=load_seconds,
                                    sixteen_text_encode_seconds=encode_seconds,weight_sha256=sha(model_path/'model.safetensors')),
                  documents=documents,queries=rows,
                  toy_top1=dict(neural=sum(x['neural_top1_correct'] for x in rows),
                                lexical_hash=sum(x['hash_top1_correct'] for x in rows),total=len(rows)),
                  lsh_compute_comparison=timings,tokenizer=local_tokenizer.diagnostics(),
                  tokenizer_matches_transformers_on_three_strings=True,
                  source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [
                      ROOT/'memory_system/vector.py',ROOT/'memory_system/lexical.py',ROOT/'memory_system/tokenization.py',Path(__file__)]})
    output = ROOT/'验证结果/检索升级验证.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in {'queries','documents','source_hashes'}},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
