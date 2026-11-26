"""Bounded sequential-write probe, never an extrapolated scalability claim."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,platform,sys,time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'阶段03_系统实现'))
from memory_system import MemoryStore

def hashes():return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'阶段03_系统实现/memory_system').glob('*.py')}

def main():
 p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=2000);p.add_argument('--seconds',type=float,default=120)
 a=p.parse_args();out=HERE/'results'/('probe_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True)
 before=hashes();tick=time.perf_counter();progress=[];count=0
 store=MemoryStore(out/'store',vector_backend='hash')
 try:
  for i in range(a.n):
   store.write('scale_v2','s1',f'Synthetic performance item {i}: building B{i%41}.',subject=f'Course{i}',predicate='building',object=f'B{i%41}',shared=True)
   count=i+1
   if count%250==0:
    row=dict(records=count,seconds=time.perf_counter()-tick);progress.append(row);print(json.dumps(row),flush=True)
   if time.perf_counter()-tick>=a.seconds:break
 finally:store.close()
 result=dict(at_utc=datetime.now(timezone.utc).isoformat(),requested=a.n,actual=count,write_and_close_seconds=time.perf_counter()-tick,
  status='completed' if count==a.n else 'stopped_at_time_budget',source_before=before,source_after=hashes(),
  source_changed=before!=hashes(),python=sys.version,platform=platform.platform(),progress=progress,
  scope='Provisional engineering probe; no 100000-record result is inferred. Source may be under development.')
 (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
