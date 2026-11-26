"""Fetch only author sources; persist successes/failures without benchmark claims."""
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import requests

HERE=Path(__file__).resolve().parent
OUT=HERE/'public_sources'
SOURCES=[
 ('locomo_README.md','https://raw.githubusercontent.com/snap-research/locomo/main/README.md'),
 ('locomo_LICENSE','https://raw.githubusercontent.com/snap-research/locomo/main/LICENSE'),
 ('locomo10.json','https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json'),
 ('longmemeval_README.md','https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/README.md'),
 ('longmemeval_LICENSE','https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/LICENSE'),
 ('longmemeval_dataset_metadata.json','https://huggingface.co/api/datasets/xiaowu0162/longmemeval'),
]

def one(source):
 name,url=source
 entry=dict(name=name,url=url,attempted_at_utc=datetime.now(timezone.utc).isoformat())
 try:
  response=requests.get(url,timeout=(5,12))
  entry.update(status_code=response.status_code,bytes=len(response.content))
  if response.status_code==200:
   (OUT/name).write_bytes(response.content)
   entry.update(status='downloaded',sha256=hashlib.sha256(response.content).hexdigest())
  else:entry['status']='http_error'
 except requests.RequestException as exc:
  entry.update(status='download_failed',error=type(exc).__name__+': '+str(exc))
 return entry

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(one,SOURCES))
 manifest=dict(attempted_at_utc=datetime.now(timezone.utc).isoformat(),sources=rows,
   benchmark_executed=False,license_status='Inspect saved author license before use; do not infer rights from repository publicity.',
   expected_labels_policy='If acquired, QA answers and evidence remain separate from extraction, memory writes and retrieval inputs.')
 (OUT/'download_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps([{k:v for k,v in row.items() if k!='error'} for row in rows],ensure_ascii=False,indent=2))

if __name__=='__main__':main()
