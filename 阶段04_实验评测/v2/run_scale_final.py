"""Hash-backend scale measurement with separate cold start and warm samples."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,importlib.metadata,json,os,platform,shutil,statistics,sys,time,uuid

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];S3=ROOT/'阶段03_系统实现'
sys.path.insert(0,str(S3));from memory_system import MemoryStore

def hashes():return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((S3/'memory_system').glob('*.py'))}
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def quantile(xs,p):
 xs=sorted(xs);pos=(len(xs)-1)*p;lo=int(pos);hi=min(len(xs)-1,lo+1)
 return xs[lo]+(xs[hi]-xs[lo])*(pos-lo)

def main():
 p=argparse.ArgumentParser();p.add_argument('--sizes',type=lambda x:[int(n) for n in x.split(',')],default=[1000,10000])
 p.add_argument('--repeats',type=int,default=3);p.add_argument('--queries',type=int,default=100);p.add_argument('--warmup',type=int,default=5)
 p.add_argument('--checkpoint-every',type=int,default=1000);a=p.parse_args()
 if min(a.sizes)<1 or a.queries<1 or a.repeats<1:raise ValueError('Positive sizes, queries and repeats required')
 args=dict(vars(a),command='scale',backend='hash',lexical_backend='bm25',tokenizer_path=None)
 before=hashes();out=HERE/'results'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_scale_hash_'+uuid.uuid4().hex[:6]);out.mkdir(parents=True)
 snap=out/'source_snapshot';snap.mkdir()
 for file in (S3/'memory_system').glob('*.py'):shutil.copyfile(file,snap/file.name)
 shutil.copyfile(__file__,snap/'run_scale_final.py')
 save(out/'environment.json',dict(at_utc=datetime.now(timezone.utc).isoformat(),arguments=args,source_hashes=before,
  python=sys.version,platform=platform.platform(),processor=platform.processor(),logical_cpus=os.cpu_count(),
  numpy_version=importlib.metadata.version('numpy'),
  load_note='Root neural inference paused; model/data download or document editing may continue. Not isolated service-level hardware.'))
 rows=[];start_all=time.perf_counter()
 for n in a.sizes:
  for repeat in range(a.repeats):
   store=MemoryStore(out/'work'/f'n{n}_r{repeat}',vector_backend='hash',lexical_backend='bm25',checkpoint_every=a.checkpoint_every)
   tick=time.perf_counter()
   try:
    for i in range(n):
     store.write('scale_v2','s1',f'Synthetic course item {i} has laboratory B{i%41}.',subject=f'Course{i}',predicate='building',object=f'B{i%41}',shared=True)
     if (i+1)%1000==0:print(f'n={n} r={repeat} wrote={i+1} elapsed={time.perf_counter()-tick:.2f}s',flush=True)
    write_sec=time.perf_counter()-tick
    def query(key):return store.query('scale_v2','s2',f'Course{key} laboratory',entity=f'Course{key}',record_access=False,token_budget=6000)
    cold=time.perf_counter();query(0);cold_ms=(time.perf_counter()-cold)*1000
    for j in range(a.warmup):query((j*7919+repeat*101)%n)
    latency=[];ann_fallbacks=0
    for j in range(a.queries):
     tick=time.perf_counter();result=query((j*7919+repeat*101)%n);latency.append((time.perf_counter()-tick)*1000)
     ann_fallbacks+=bool(result.get('ann',{}).get('exact_fallback'))
    stats_before=store.stats();store.checkpoint();stats_after=store.stats()
    row=dict(n=n,repeat=repeat,queries=len(latency),warmup_queries=a.warmup,index_build_and_cold_query_ms=cold_ms,
     write_seconds=write_sec,writes_per_second=n/write_sec,mean_query_ms=statistics.mean(latency),
     p50_query_ms=quantile(latency,.5),p95_query_ms=quantile(latency,.95),p99_query_ms=quantile(latency,.99),
     exact_fallbacks=ann_fallbacks,checkpoint_every=a.checkpoint_every,
     bytes_before_checkpoint=stats_before['bytes_by_type'],bytes_after_checkpoint=stats_after['bytes_by_type'])
    rows.append(row);save(out/'raw_scale.json',rows);print(json.dumps(row),flush=True)
   finally:store.close()
 changed=before!=hashes()
 result=dict(experiment='scale_v2',status='provisional_source_changed' if changed else 'completed',source_changed=changed,
  source_before=before,source_after=hashes(),results=rows,elapsed_seconds=time.perf_counter()-start_all,
  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  scope='Actual single-writer fsync-ACK synthetic hash load; cold-start separated; no 100000-row inference')
 save(out/'summary.json',result);print('OUTPUT '+str(out),flush=True)
 if changed:raise RuntimeError('Source changed; retained as provisional')

if __name__=='__main__':main()
