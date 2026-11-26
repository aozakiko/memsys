"""Versioned retrieval experiments with label-isolated inputs and source hashes.

No LLM answers are generated here. Scores are evidence/session retrieval and
constraint diagnostics. Original public QA answers never enter memory calls.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import argparse,csv,hashlib,importlib.metadata,json,os,platform,shutil,statistics,sys,time,uuid

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
S3=ROOT/'阶段03_系统实现';sys.path.insert(0,str(S3))
from memory_system import MemoryStore

VARIANTS={
 'full':{},
 'vector_only':dict(enable_lexical=False,enable_structure=False),
 'lexical_only':dict(enable_semantic=False,enable_structure=False),
 'graph_only':dict(enable_semantic=False,enable_lexical=False),
 'no_graph':dict(enable_structure=False),
 'no_mmr':dict(enable_mmr=False),
}

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def records(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').split('\n') if x.strip()]
def write_json(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def hash_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def source_hashes():return {p.name:hash_file(p) for p in sorted((S3/'memory_system').glob('*.py'))}
def percentile(values,q):
 if not values:return None
 values=sorted(values);pos=(len(values)-1)*q;lo=int(pos);hi=min(len(values)-1,lo+1)
 return values[lo]+(values[hi]-values[lo])*(pos-lo)

def environment(args):
 dependencies={}
 for package in ['torch','transformers','numpy','tokenizers']:
  try:dependencies[package]=importlib.metadata.version(package)
  except importlib.metadata.PackageNotFoundError:dependencies[package]=None
 return dict(at_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,platform=platform.platform(),cpu=os.cpu_count(),
  dependencies=dependencies,arguments=vars(args),source_hashes=source_hashes(),runner_sha256=hash_file(__file__))

def models(args):
 embedder=None;tokenizer=None
 if args.backend=='bge':
  from memory_system.vector import TransformersEmbedding
  options=dict(batch_size=args.batch_size,threads=4)
  if args.query_prefix is not None:options['query_prefix']=args.query_prefix
  embedder=TransformersEmbedding(args.embedding_path,**options)
 if args.tokenizer_path:
  from memory_system.tokenization import HuggingFaceTokenizer
  tokenizer=HuggingFaceTokenizer(args.tokenizer_path)
 return embedder,tokenizer

def make_store(path,args,embedder,tokenizer):
 options=dict(vector_backend='hash',lexical_backend=args.lexical_backend,checkpoint_every=args.checkpoint_every)
 if embedder is not None:options['embedder']=embedder
 if tokenizer is not None:options['default_tokenizer']=tokenizer
 return MemoryStore(path,**options)

def output(args):
 path=HERE/'results'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+args.command+'_'+args.backend+'_'+uuid.uuid4().hex[:6]);path.mkdir(parents=True)
 write_json(path/'environment.json',environment(args));snap=path/'source_snapshot';snap.mkdir()
 for p in (S3/'memory_system').glob('*.py'):shutil.copyfile(p,snap/p.name)
 shutil.copyfile(__file__,snap/'run_v2.py')
 return path

def add_rows(out,rows):
 (out/'raw_queries.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,default=str)+'\n' for x in rows),encoding='utf-8')

def evidence_metrics(rows):
 answerable=[r for r in rows if r.get('expected_events')]
 negative=[r for r in rows if r.get('expects_empty')]
 return dict(queries=len(rows),answerable=len(answerable),
  evidence_recall=sum(r['evidence_recall'] for r in answerable)/len(answerable) if answerable else None,
  complete_evidence_rate=sum(r['complete_evidence'] for r in answerable)/len(answerable) if answerable else None,
  constraint_violations=sum(bool(r['constraint_violation']) for r in rows),
  negative_queries=len(negative),empty_package_rate_on_negative=sum(not r['returned_ids'] for r in negative)/len(negative) if negative else None,
  mean_query_ms=statistics.mean(r['query_ms'] for r in rows),p99_query_ms=percentile([r['query_ms'] for r in rows],.99),
  note='Empty package rate is a retrieval diagnostic, not model refusal accuracy.')

def run_campus(args,out,embedder,tokenizer):
 data=HERE/'data';groups=[g for g in records(data/'events.jsonl') if g['split']==args.split]
 if args.limit_groups:groups=groups[:args.limit_groups]
 queries=records(data/'queries.public.jsonl');raw=[]
 for gi,group in enumerate(groups):
  store=make_store(out/'work'/group['group_id'],args,embedder,tokenizer);mapping=defaultdict(set);applied=0
  try:
   foreign=group['foreign_event'];f=store.write(foreign['user_id'],foreign['session_id'],foreign['content'],now=foreign['write']['valid_from'],**foreign['write'])
   mapping[f['id']].add(foreign['event_id'])
   qs=sorted([q for q in queries if q['group_id']==group['group_id']],key=lambda q:q['after_event'])
   for q in qs:
    pending=group['events'][applied:q['after_event']]
    if pending:store.precompute_embeddings([e['content'] for e in pending])
    for event in pending:
     result=store.write(group['user_id'],event['session_id'],event['content'],now=event['write']['valid_from'],**event['write'])
     mapping[result['id']].add(event['event_id']);applied+=1
    options=dict(q['options']);options['now']=options['as_of']
    if tokenizer is not None:
     # This conversion was fixed in the runner before scoring any v2 output.
     options['token_budget']=round(options['token_budget']*256/1200)
    for variant in args.variants:
     start=time.perf_counter();result=store.query(group['user_id'],q['session_id'],q['text'],record_access=False,**options,**VARIANTS[variant]);ms=(time.perf_counter()-start)*1000
     returned={event for m in result['memories'] for event in mapping[m['id']]}
     raw.append(dict(query_id=q['query_id'],group_id=group['group_id'],category=q['category'],variant=variant,
      question=q['text'],after_event=applied,query_ms=ms,returned_ids=[m['id'] for m in result['memories']],
      returned_events=sorted(returned),budget_method=result['budget_method'],used_budget=result['used_tokens'],budget=result['token_budget'],
      embedding_backend=result['embedding_backend'],candidate_count=result['candidate_count'],ann=result['ann'],memories=result['memories']))
  finally:store.close()
  add_rows(out,raw);print(f'campus {gi+1}/{len(groups)} groups, {len(raw)} retrievals',flush=True)
 # Scoring labels are loaded only after all memory and query operations finish.
 labels={x['query_id']:x for x in records(data/'labels.private.jsonl')}
 for row in raw:
  label=labels[row['query_id']];need=set(label['evidence_events']);found=set(row['returned_events'])
  row.update(expected_events=sorted(need),expects_empty=label['expects_empty'],
   evidence_recall=len(need&found)/len(need) if need else None,complete_evidence=bool(need) and need<=found,
   constraint_violation=sorted(found&set(label['forbidden_events'])))
 add_rows(out,raw)
 metrics={v:evidence_metrics([r for r in raw if r['variant']==v]) for v in args.variants}
 categories={v:{cat:evidence_metrics([r for r in raw if r['variant']==v and r['category']==cat]) for cat in sorted({r['category'] for r in raw})} for v in args.variants}
 return dict(experiment='difficult_campus_retrieval',split=args.split,data_manifest=read_json(data/'manifest.json'),results=metrics,categories=categories,
  scope='Synthetic structured-input evidence retrieval; not free-text extraction, human annotation or LLM QA.',
  budget_policy='All compared routes share the same package cost; byte budgets 1200/2400/3600/4800 become 256/512/768/1024 with the supplied real model tokenizer.')

def run_public(args,out,embedder,tokenizer):
 prepared=HERE/'public_prepared'/args.condition
 groups=records(prepared/'events_queries.public.jsonl')
 if args.limit_groups:groups=groups[:args.limit_groups]
 raw=[]
 for gi,group in enumerate(groups):
  store=make_store(out/'work'/group['group_id'],args,embedder,tokenizer);source_map={}
  try:
   store.precompute_embeddings([event['content'] for event in group['events']])
   for event in group['events']:
    result=store.write(group['user_id'],event['session_id'],event['content'],kind='episode',
     subject=event['source_session'],predicate='conversation_chunk',object=event['event_id'],shared=True,
     valid_from=event['source_time'],now=event['source_time'],importance=.5,deduplicate=False,resolve_conflicts=False)
    source_map[result['id']]=event['source_session']
   for variant in args.variants:
    if variant=='graph_only':continue # No gold-derived entities or graph triples are supplied.
    start=time.perf_counter();result=store.query(group['user_id'],'question',group['question'],as_of=group['question_date'],now=group['question_date'],
     top_k=args.top_k,token_budget=args.public_budget,record_access=False,candidate_count=40,**VARIANTS[variant]);ms=(time.perf_counter()-start)*1000
    ordered=[]
    for m in result['memories']:
     sid=source_map[m['id']]
     if sid not in ordered:ordered.append(sid)
    raw.append(dict(question_id=group['group_id'],question=group['question'],question_type=group['question_type'],variant=variant,
     input_memory_chunks=len(group['events']),returned_sessions=ordered,returned_ids=[m['id'] for m in result['memories']],
     query_ms=ms,budget_method=result['budget_method'],used_budget=result['used_tokens'],budget=result['token_budget'],
     embedding_backend=result['embedding_backend'],ann=result['ann'],memories=result['memories']))
  finally:store.close()
  add_rows(out,raw);print(f'public {gi+1}/{len(groups)} groups, {len(raw)} retrievals',flush=True)
 labels={x['question_id']:x for x in records(prepared/'labels.private.jsonl')}
 for row in raw:
  need=set(labels[row['question_id']]['answer_sessions']);found=set(row['returned_sessions'])
  row.update(expected_support_sessions=sorted(need),support_session_recall=len(need&found)/len(need) if need else None,
   all_support_sessions=bool(need) and need<=found)
 add_rows(out,raw);metrics={}
 for variant in sorted({r['variant'] for r in raw}):
  chosen=[r for r in raw if r['variant']==variant];positive=[r for r in chosen if r['expected_support_sessions']]
  metrics[variant]=dict(questions=len(chosen),support_session_recall=statistics.mean(r['support_session_recall'] for r in positive) if positive else None,
   all_support_sessions_rate=statistics.mean(r['all_support_sessions'] for r in positive) if positive else None,
   mean_query_ms=statistics.mean(r['query_ms'] for r in chosen),p99_query_ms=percentile([r['query_ms'] for r in chosen],.99))
 return dict(experiment='author_public_support_session_retrieval',source_manifest=read_json(prepared/'manifest.json'),results=metrics,
  scope='Fixed 20-question subset and chunked supporting-session proxy, not official full-set QA. Oracle condition is disclosed when used.',
  model_language_note='The BGE-small-zh embedding model is Chinese-oriented while LongMemEval is English; this is a pipeline check, not a tuned English leaderboard configuration.')

def run_scale(args,out,embedder,tokenizer):
 rows=[]
 for n in args.sizes:
  for repeat in range(args.repeats):
   store=make_store(out/'work'/f'n{n}_r{repeat}',args,embedder,tokenizer);tick=time.perf_counter()
   try:
    for i in range(n):
     store.write('scale_v2','s1',f'Synthetic course item {i} has laboratory B{i%41}.',subject=f'Course{i}',predicate='building',object=f'B{i%41}',shared=True)
     if (i+1)%1000==0:print(f'scale n={n} repeat={repeat}: wrote {i+1}, {time.perf_counter()-tick:.2f}s',flush=True)
    write_seconds=time.perf_counter()-tick;lat=[]
    for i in range(args.queries):
     key=(i*7919+repeat*101)%n;start=time.perf_counter()
     store.query('scale_v2','s2',f'Course{key} laboratory',entity=f'Course{key}',record_access=False,token_budget=6000)
     lat.append((time.perf_counter()-start)*1000)
    before=store.stats();store.checkpoint();after=store.stats()
    rows.append(dict(n=n,repeat=repeat,write_seconds=write_seconds,writes_per_second=n/write_seconds,queries=len(lat),
     mean_query_ms=statistics.mean(lat),p50_query_ms=percentile(lat,.5),p95_query_ms=percentile(lat,.95),p99_query_ms=percentile(lat,.99),
     bytes_before_checkpoint=before['bytes_by_type'],bytes_after_checkpoint=after['bytes_by_type'],checkpoint_every=args.checkpoint_every))
   finally:store.close()
   write_json(out/'raw_scale.json',rows)
 return dict(experiment='scale_v2',results=rows,scope='Actual measured synthetic load; no extrapolated 100000-row performance.')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['campus','public','scale'])
 p.add_argument('--backend',choices=['hash','bge'],default='hash');p.add_argument('--embedding-path',type=Path,default=S3/'models/bge-small-zh-v1.5')
 p.add_argument('--tokenizer-path',type=Path);p.add_argument('--batch-size',type=int,default=16)
 p.add_argument('--query-prefix',default=None,help='Explicit retrieval instruction; use the publisher English prefix for an English model')
 p.add_argument('--lexical-backend',choices=['bm25','overlap'],default='bm25');p.add_argument('--split',choices=['dev','test'],default='test')
 p.add_argument('--variants',type=lambda s:s.split(','),default=['full','vector_only','lexical_only','graph_only','no_graph','no_mmr'])
 p.add_argument('--limit-groups',type=int);p.add_argument('--checkpoint-every',type=int,default=1000)
 p.add_argument('--condition',choices=['oracle','s_cleaned'],default='s_cleaned');p.add_argument('--top-k',type=int,default=5);p.add_argument('--public-budget',type=int,default=4096)
 p.add_argument('--sizes',type=lambda s:[int(x) for x in s.split(',')],default=[1000,10000]);p.add_argument('--repeats',type=int,default=3);p.add_argument('--queries',type=int,default=100)
 p.add_argument('--allow-source-changes',action='store_true',help='Only for development smoke; final outputs are marked provisional')
 args=p.parse_args()
 if any(v not in VARIANTS for v in args.variants):raise ValueError('Unknown variant')
 out=output(args);before=source_hashes();tick=time.perf_counter()
 try:
  embedder,tokenizer=models(args);result=globals()['run_'+args.command](args,out,embedder,tokenizer)
  changed=before!=source_hashes()
  result.update(status='provisional_source_changed' if changed or args.allow_source_changes else 'completed',source_changed=changed,
   source_before=before,source_after=source_hashes(),elapsed_seconds=time.perf_counter()-tick,runner_sha256=hash_file(__file__),output=str(out))
  write_json(out/'summary.json',result)
  if changed and not args.allow_source_changes:raise RuntimeError('Source changed during run; scores retained as provisional, not final.')
  print(json.dumps({k:v for k,v in result.items() if k not in ['categories','source_before','source_after','source_manifest']},ensure_ascii=False,indent=2),flush=True)
 except Exception as exc:
  if not (out/'summary.json').exists():write_json(out/'summary.json',dict(status='failed',error=repr(exc),source_before=before,source_after=source_hashes()))
  raise

if __name__=='__main__':main()
