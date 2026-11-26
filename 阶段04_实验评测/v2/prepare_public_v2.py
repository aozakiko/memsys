"""Prepare fixed author-data subset with all answer annotations quarantined."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,re

HERE=Path(__file__).resolve().parent

def sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def jsonl(path,rows):path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')

def normalized_time(value):
 match=re.search(r'(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})',value)
 if not match:raise ValueError('Unsupported author date: '+value)
 y,m,d,h,minute=match.groups()
 return f'{y}-{m}-{d}T{h}:{minute}:00Z'

def chunks(text,size):
 while len(text)>size:
  cut=max(text.rfind('\n',0,size),text.rfind(' ',0,size))
  if cut<size//2:cut=size
  yield text[:cut];text=text[cut:].lstrip()
 if text:yield text

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--questions',type=int,default=20)
 p.add_argument('--chunk-chars',type=int,default=1600);a=p.parse_args()
 data=json.loads(a.source.read_text(encoding='utf-8'))
 if len({x['question_id'] for x in data})!=len(data):raise ValueError('Question IDs not unique')
 selected=sorted(data,key=lambda x:sha(x['question_id']))[:a.questions]
 condition='oracle' if 'oracle' in a.source.name else 's_cleaned'
 out=HERE/'public_prepared'/condition;out.mkdir(parents=True,exist_ok=True)
 inputs=[];labels=[]
 for item in selected:
  qid=item['question_id'];uid='public_'+sha(qid)[:16]
  group=dict(group_id=qid,user_id=uid,question=item['question'],question_type=item['question_type'],
   question_date=normalized_time(item['question_date']),events=[])
  # No original session ID or has_answer annotation enters public inputs.
  opaque={original:'s_'+sha(qid+'|'+original)[:16] for original in item['haystack_session_ids']}
  for sid,date,turns in zip(item['haystack_session_ids'],item['haystack_dates'],item['haystack_sessions']):
   session=opaque[sid];when=normalized_time(date)
   content='\n'.join(str(t['role'])+': '+str(t['content']) for t in turns)
   for index,chunk in enumerate(chunks(content,a.chunk_chars)):
    group['events'].append(dict(event_id=session+f'_c{index:04d}',session_id=session,source_session=session,
      source_time=when,content='Session time: '+date+'\n'+chunk))
  group['events'].sort(key=lambda x:(x['source_time'],x['event_id']))
  inputs.append(group)
  labels.append(dict(question_id=qid,answer=item['answer'],answer_sessions=[opaque[sid] for sid in item['answer_session_ids']],
   original_answer_session_ids=item['answer_session_ids'],unanswerable=not bool(item['answer_session_ids'])))
 jsonl(out/'events_queries.public.jsonl',inputs);jsonl(out/'labels.private.jsonl',labels)
 manifest=dict(prepared_at_utc=datetime.now(timezone.utc).isoformat(),source_file=str(a.source),
  source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),source_condition=condition,
  source_revision='98d7416c24c778c2fee6e6f3006e7a073259d48f',declared_license='MIT (author dataset card)',
  author_dataset='xiaowu0162/longmemeval-cleaned',selection_rule='first N ascending SHA256(question_id), fixed before any system result',
  total_source_questions=len(data),selected_questions=len(inputs),question_ids=[x['group_id'] for x in inputs],
  memory_chunks=sum(len(x['events']) for x in inputs),chunk_chars=a.chunk_chars,chunk_overlap=0,
  session_identifier_policy='All original IDs remapped to opaque SHA256-derived values; original answer/no-answer prefixes are not exposed.',
  removed_gold_fields=['answer','answer_session_ids','has_answer'],
  private_gold_files=['labels.private.jsonl'],
  time_convention='Author dates have no timezone. UTC normalization is a deterministic ordering convention, not a claim about the original locale.',
  evaluation_note='Supporting-session recall is a retrieval proxy. A chunk from a support session need not contain the exact answer. This is not official QA scoring.',
  input_sha256=hashlib.sha256((out/'events_queries.public.jsonl').read_bytes()).hexdigest(),
  labels_sha256=hashlib.sha256((out/'labels.private.jsonl').read_bytes()).hexdigest(),
  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
