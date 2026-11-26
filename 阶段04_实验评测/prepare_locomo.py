"""Convert an author-provided local LoCoMo JSON without leaking QA answers.

No model calls are performed. Review source license before obtaining data. The
converted text events require a separately evaluated extraction/model pipeline.
"""
import argparse
import hashlib
import json
from pathlib import Path


def convert(source,out):
    data=json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(data,list):raise ValueError('Expected author JSON top-level list')
    groups=[]
    for index,item in enumerate(data):
        conversation=item.get('conversation')
        if not isinstance(conversation,dict):raise ValueError(f'No conversation mapping at item {index}')
        events=[]
        keys=sorted((k for k,v in conversation.items() if k.startswith('session_') and isinstance(v,list)),key=lambda s:int(s.split('_')[1]))
        for key in keys:
            for turn in conversation[key]:
                if not isinstance(turn,dict) or 'text' not in turn:continue
                events.append(dict(event_id=str(turn.get('dia_id',f'{key}_{len(events)}')),session_id=key,
                                   source_time=conversation.get(key+'_date_time'),
                                   speaker=turn.get('speaker'),content=turn['text']))
        if not events:raise ValueError(f'No text events at item {index}')
        questions=[]
        for j,qa in enumerate(item.get('qa',[])):
            questions.append(dict(query_id=f'locomo_{index:02d}_q{j:04d}',question=qa.get('question'),
                                  expected=dict(answer=qa.get('answer'),evidence=qa.get('evidence',[]),category=qa.get('category')),
                                  after_event=len(events)))
        groups.append(dict(group_id=str(item.get('sample_id',f'locomo_{index:02d}')),events=events,queries=questions,
                           source='snap-research/locomo author format',split='unassigned_do_not_randomly_split_turns',synthetic=False,
                           extraction_status='not_executed',qa_status='not_executed'))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(''.join(json.dumps(g,ensure_ascii=False)+'\n' for g in groups),encoding='utf-8')
    meta=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),conversations=len(groups),
              turns=sum(len(g['events']) for g in groups),questions=sum(len(g['queries']) for g in groups),
              evaluated=False,notice='Conversion only; expected labels are separated and must never enter extraction or retrieval calls.')
    out.with_suffix('.manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();convert(a.source,a.output)
