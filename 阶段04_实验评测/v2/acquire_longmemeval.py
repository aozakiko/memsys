"""Download author-published fixed-revision dataset through a named mirror.

No workspace data is sent. Large files are verified against published Git-LFS
SHA-256. Dataset metadata declares MIT; source files and provenance are retained.
"""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import time
import requests

HERE=Path(__file__).resolve().parent
OUT=HERE/'public_sources'/'longmemeval-cleaned'
REPO='xiaowu0162/longmemeval-cleaned'
REV='98d7416c24c778c2fee6e6f3006e7a073259d48f'
API='https://hf-mirror.com/api/datasets/'+REPO
BASE='https://hf-mirror.com/datasets/'+REPO+'/resolve/'+REV+'/'

def save_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def download(item):
 name=item['path'];dest=OUT/name;expected=item.get('lfs',{}).get('oid')
 row=dict(file=name,canonical_url='https://huggingface.co/datasets/'+REPO+'/resolve/'+REV+'/'+name,
  transport_url=BASE+name,revision=REV,expected_bytes=item['size'],expected_lfs_sha256=expected)
 if dest.exists() and (not expected or hashlib.sha256(dest.read_bytes()).hexdigest()==expected):
  row.update(status='verified_existing',bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest());return row
 part=dest.with_suffix(dest.suffix+'.partial');tick=time.perf_counter()
 try:
  response=requests.get(BASE+name,stream=True,timeout=(8,45));response.raise_for_status()
  digest=hashlib.sha256();total=0
  with part.open('wb') as f:
   for chunk in response.iter_content(1024*1024):
    if not chunk:continue
    total+=len(chunk)
    if total>item['size']+1024:raise ValueError('Download larger than published size')
    f.write(chunk);digest.update(chunk)
  actual=digest.hexdigest()
  if total!=item['size']:raise ValueError(f'Size mismatch: {total} != {item["size"]}')
  if expected and actual!=expected:raise ValueError('LFS SHA-256 mismatch')
  part.replace(dest);row.update(status='downloaded_verified',bytes=total,sha256=actual,seconds=time.perf_counter()-tick)
 except Exception as exc:
  row.update(status='download_failed',error=type(exc).__name__+': '+str(exc),partial_bytes=part.stat().st_size if part.exists() else 0)
 return row

def main():
 p=argparse.ArgumentParser();p.add_argument('--include-s',action='store_true');a=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 metadata=requests.get(API,timeout=(8,20));metadata.raise_for_status();save_json(OUT/'repository_metadata.json',metadata.json())
 tree=requests.get(API+'/tree/'+REV,timeout=(8,20));tree.raise_for_status();tree=tree.json();save_json(OUT/'repository_tree.json',tree)
 wanted={'README.md','longmemeval_oracle.json'}
 if a.include_s:wanted.add('longmemeval_s_cleaned.json')
 selected=[x for x in tree if x['path'] in wanted]
 manifest=dict(acquired_at_utc=datetime.now(timezone.utc).isoformat(),repository=REPO,revision=REV,
  transport='hf-mirror.com cache of the author Hugging Face repository',canonical_repository='https://huggingface.co/datasets/'+REPO,
  declared_license=metadata.json().get('cardData',{}).get('license'),
  dataset_version_note='Author cleaned version; do not mix with the deprecated original or quote original-paper scores as comparable.',
  selection='oracle plus s_cleaned' if a.include_s else 'oracle only',files=[],benchmark_executed=False)
 save_json(OUT/'acquisition_manifest.json',manifest)
 with ThreadPoolExecutor(max_workers=2) as pool:
  for result in pool.map(download,selected):
   manifest['files'].append(result);save_json(OUT/'acquisition_manifest.json',manifest)
   print(json.dumps(result,ensure_ascii=False),flush=True)
 manifest['finished_at_utc']=datetime.now(timezone.utc).isoformat();save_json(OUT/'acquisition_manifest.json',manifest)

if __name__=='__main__':main()
