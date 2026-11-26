"""Bounded HTTP-range acquisition with exact length/range and LFS verification."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,time
import requests
from acquire_longmemeval import OUT,BASE,REV

NAME='longmemeval_s_cleaned.json';SIZE=277383467
SHA='d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
CHUNK=4*1024*1024

def fetch(bounds):
 start,end=bounds
 response=requests.get(BASE+NAME,headers={'Range':f'bytes={start}-{end}'},timeout=(6,25))
 expected=f'bytes {start}-{end}/{SIZE}'
 if response.status_code!=206 or response.headers.get('Content-Range')!=expected:
  raise ValueError(f'Unexpected range {response.status_code} {response.headers.get("Content-Range")} != {expected}')
 if len(response.content)!=end-start+1:raise ValueError('Short range body')
 return start,response.content

def main():
 OUT.mkdir(parents=True,exist_ok=True);dest=OUT/NAME;part=OUT/(NAME+'.range.partial');tick=time.perf_counter()
 if dest.exists() and dest.stat().st_size==SIZE and hashlib.sha256(dest.read_bytes()).hexdigest()==SHA:
  print('Fixed-revision file already fully verified; keeping original acquisition record.',flush=True);return
 ranges=[(s,min(SIZE-1,s+CHUNK-1)) for s in range(0,SIZE,CHUNK)]
 row=dict(at_utc=datetime.now(timezone.utc).isoformat(),revision=REV,file=NAME,
  transport='hf-mirror.com fixed-revision resolve, public CDN HTTP ranges',expected_bytes=SIZE,expected_lfs_sha256=SHA,
  workers=6,range_bytes=CHUNK,previous_attempt='Whole-file stream was manually stopped after prolonged poor progress; its incomplete body is not used as the dataset.')
 try:
  with ThreadPoolExecutor(max_workers=6) as pool,part.open('wb') as f:
   futures=[pool.submit(fetch,b) for b in ranges]
   for index,future in enumerate(as_completed(futures)):
    start,data=future.result();f.seek(start);f.write(data)
    if (index+1)%8==0:print(f'ranges {index+1}/{len(ranges)} ({time.perf_counter()-tick:.1f}s)',flush=True)
  actual=hashlib.sha256(part.read_bytes()).hexdigest()
  if part.stat().st_size!=SIZE or actual!=SHA:raise ValueError('Final size/SHA mismatch')
  part.replace(dest);row.update(status='downloaded_verified',bytes=SIZE,sha256=actual,seconds=time.perf_counter()-tick)
 except Exception as exc:row.update(status='download_failed',error=type(exc).__name__+': '+str(exc),seconds=time.perf_counter()-tick)
 (OUT/'range_acquisition.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
 manifest=json.loads((OUT/'acquisition_manifest.json').read_text(encoding='utf-8'));manifest['files'].append(row)
 manifest['finished_at_utc']=datetime.now(timezone.utc).isoformat();(OUT/'acquisition_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(row,ensure_ascii=False,indent=2),flush=True)
 if row['status']!='downloaded_verified':raise RuntimeError(row['error'])

if __name__=='__main__':main()
