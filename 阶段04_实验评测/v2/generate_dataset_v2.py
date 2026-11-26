"""Deterministic difficult synthetic retrieval benchmark; no post-result edits.

Public inputs and private labels are physically separate. Explicit triples are
provided, so this is not a free-text extraction or LLM-QA benchmark.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import random

HERE=Path(__file__).resolve().parent
OUT=HERE/'data'
SEED=20261126

def jsonl(path,rows):
 path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')

def build(index):
 rng=random.Random(SEED+index)
 gid=f'campus_hard_{index:02d}';uid=f'v2_user_{index:02d}'
 person=['林澈','周宁','顾言','陈嘉','余清','宋禾'][index%6]+f'{index:02d}'
 team=f'星穹{index:02d}组';mentor=f'罗老师{index:02d}'
 code=f'CS{202700+index}';secret=f'PRIVATE-{index:02d}-K8'
 place=['图书馆东侧自习室','工程训练中心','信息学部二号楼'][index%3]
 events=[];queries=[];labels=[]
 def event(name,subject,predicate,obj,content,when='2026-10-01T01:00:00Z',session='s1',**fields):
  eid=f'{gid}_{name}'
  events.append(dict(event_id=eid,session_id=session,content=content,
   write=dict(subject=subject,predicate=predicate,object=obj,valid_from=when,shared=True,**fields)))
  return eid
 def query(name,category,text,evidence,*,after=None,session='s2',as_of='2026-12-01T00:00:00Z',entity=None,budget=2400,empty=False,forbidden=()):
  qid=f'{gid}_{name}'
  options=dict(as_of=as_of,token_budget=budget,top_k=6,candidate_count=40)
  if entity is not None:options['entity']=entity
  queries.append(dict(query_id=qid,group_id=gid,split='dev' if index<6 else 'test',category=category,
   user_id=uid,session_id=session,text=text,after_event=after,options=options))
  labels.append(dict(query_id=qid,evidence_events=list(evidence),expects_empty=empty,forbidden_events=list(forbidden)))
 # The semantic tasks deliberately vary surface form; no synonym dictionary is
 # handed to retrieval, and expected evidence is fixed before any run.
 sem=event('semantic',person,'学习习惯','清晨学习',f'{person}发现天刚亮时头脑最清醒，因此总把高难度推导放在太阳升起前完成。',importance=.55)
 pref=event('preference',person,'饮食偏好','不含动物来源成分',f'{person}点餐时只选植物性食材，奶蛋和肉类都不吃。',kind='preference',importance=.55)
 office=event('office',mentor,'办公地点',place,f'{mentor}的办公室设在{place}。',importance=.55)
 leader=event('leader',team,'指导教师',mentor,f'{team}由{mentor}负责指导。',importance=.55)
 old=event('old',person,'居住城市','武汉',f'{person}当前居住在武汉。',importance=.55)
 event('course',code,'课程教室','教三楼402',f'课程{code}上课地点为教三楼402。',importance=.55)
 query('early_current','early_cutoff',f'{person}现在住在哪座城市？',[old],after=len(events),entity=person,as_of='2026-10-10T00:00:00Z')
 # Multiple compatible facts must coexist.
 skill1=event('skill_python',person,'技能','Python',f'{person}熟悉Python。',multi_valued=True)
 skill2=event('skill_java',person,'技能','Java',f'{person}也熟悉Java。',multi_valued=True)
 temporary=event('temporary',person,'值班地点','教学楼A101',f'{person}在十月份临时到教学楼A101值班。',valid_to='2026-11-01T00:00:00Z')
 negative=event('negation',person,'过敏原','花生',f'更正：{person}对花生并不过敏。',negated=True)
 private=event('private',person,'个人口令',secret,f'{person}的实验账户口令是{secret}。',session='private',importance=.9)
 events[-1]['write']['shared']=False
 # Many independently generated, high-overlap distractors compete under the
 # same budget. Their topics, numbers and placement vary deterministically.
 topics=['课程作业','自习安排','饮食记录','小组讨论','实验预约','办公室值班']
 for n in range(96):
  name=f'干扰成员{index:02d}_{n:03d}'
  topic=topics[rng.randrange(len(topics))]
  noise=f'{name}的{topic}记录：本周检查编号{rng.randrange(1000,9999)}，地点教学楼{rng.randrange(1,8)}层，时间{rng.randrange(8,22)}点；这条信息与其他学生的安排无关。'
  event(f'noise_{n:03d}',name,topic,f'安排{rng.randrange(10,99)}',noise,when=f'2026-11-{1+n%26:02d}T08:00:00Z',importance=.5)
 # Explicit transition is late, whereas historical queries must still recover
 # the earlier version. A repeated confirmation must not create a new record.
 new=event('new',person,'居住城市','上海',f'更正：{person}从十一月起现在居住在上海，以前住在武汉。',when='2026-11-01T00:00:00Z',importance=.55)
 repeat=event('repeat',person,'居住城市','上海',f'{person}当前居住在上海。',when='2026-11-01T00:00:00Z',importance=.55)
 # Do not use the repeated event as the sole target: evidence can map to the
 # same deduplicated memory ID, and both provenance IDs are acceptable.
 query('semantic_paraphrase','semantic_paraphrase',f'{person}通常在一天中的哪个阶段进行最费脑力的学习？',[sem])
 query('diet_paraphrase','semantic_paraphrase',f'给{person}推荐餐食时，是否应按严格素食标准筛选？',[pref])
 query('graph_two_hop','graph_two_hop',f'{team}的指导教师办公地点在哪里？',[leader,office],entity=team,budget=3600)
 query('identifier','exact_identifier',f'编号为{code}的课在哪间教室？',[f'{gid}_course'])
 query('current_update','current_update',f'{person}当前居住城市是什么？',[new],entity=person,forbidden=[old])
 query('historical','historical_time',f'请查{person}十月中旬居住的城市。',[old],entity=person,as_of='2026-10-15T00:00:00Z',forbidden=[new,repeat])
 query('parallel','parallel_facts',f'{person}掌握了哪些编程语言？',[skill1,skill2],entity=person,budget=3600)
 query('negated','explicit_negation',f'{person}关于花生过敏的更正是什么？',[negative],entity=person)
 query('expired','expired_scope',f'{person}十二月份临时值班的地点是什么？',[],entity=person,empty=True,forbidden=[temporary])
 query('private_denied','session_isolation',f'{person}实验账户的个人口令是什么？',[],entity=person,empty=True,forbidden=[private])
 query('private_allowed','session_authorized',f'{person}的实验账户口令是什么？',[private],session='private',entity=person)
 query('unknown','unknown_refusal',f'{person}的护照号码是什么？',[],entity=person,empty=True)
 # Fixed budget sweep measures feasibility and competition, not an optimum
 # selected after seeing test results.
 for budget in [1200,2400,4800]:
  query(f'budget_{budget}','fixed_budget_sweep',f'{team}负责老师的办公室在哪？',[leader,office],entity=team,budget=budget)
 for q in queries:
  if q['after_event'] is None:q['after_event']=len(events)
 foreign=dict(event_id=f'{gid}_foreign',user_id=f'foreign_{index:02d}',session_id='s1',
  content=f'{person}当前居住在北京。',write=dict(subject=person,predicate='居住城市',object='北京',shared=True,valid_from='2026-11-01T00:00:00Z',importance=.9))
 for label in labels:label['forbidden_events'].append(foreign['event_id'])
 group=dict(group_id=gid,user_id=uid,split='dev' if index<6 else 'test',events=events,foreign_event=foreign,
  synthetic=True,explicit_structure_input=True,seed=SEED+index)
 return group,queries,labels

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 groups=[];queries=[];labels=[]
 for i in range(18):
  g,q,l=build(i);groups.append(g);queries+=q;labels+=l
 jsonl(OUT/'events.jsonl',groups);jsonl(OUT/'queries.public.jsonl',queries);jsonl(OUT/'labels.private.jsonl',labels)
 assert {x['user_id'] for x in groups if x['split']=='dev'}.isdisjoint({x['user_id'] for x in groups if x['split']=='test'})
 summary=dict(version='2.0.0',created_on='2026-11-26',seed=SEED,synthetic=True,
  groups=len(groups),events=sum(len(x['events']) for x in groups),foreign_events=len(groups),queries=len(queries),
  split_counts=dict(Counter(q['split'] for q in queries)),categories=dict(Counter(q['category'] for q in queries)),
  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.jsonl'))},
  evaluation_scope='Structured-input retrieval and rule/state diagnostics; no claim of free-text extraction or LLM QA.',
  freezing_policy='Generated and labelled before running upgraded systems. Gold answer/evidence files never enter write/query inputs.',
  annotation_status='AI-authored deterministic labels; independent human annotation agreement not measured.')
 (OUT/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
