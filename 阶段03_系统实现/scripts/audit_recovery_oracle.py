"""Read-only source copy audit: retrieval misses are not a durability oracle."""
from pathlib import Path
import json
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from memory_system import MemoryStore

def main():
    source=ROOT.parent/'阶段04_实验评测'/'results'/'20261126_194626_recovery_511944'
    summaries=[]
    for trial in sorted((source/'work').glob('trial*')):
        acks=[]
        for line in (trial/'ack.jsonl').read_text(encoding='utf-8').splitlines():
            try:acks.append(json.loads(line))
            except json.JSONDecodeError:pass
        with tempfile.TemporaryDirectory(prefix='recovery_oracle_audit_') as temp:
            target=Path(temp)/'copy';shutil.copytree(trial/'store',target)
            with MemoryStore(target) as store:
                state=store.snapshot();ids=set(state.memories)
                print('ACK_FIELDS',sorted(acks[0]) if acks else [])
                missing=[];bad=[];narrow_misses=0;wide_misses=0
                for ack in acks:
                    key=ack.get('id',ack.get('memory_id'))
                    expected_subject=f"Record{ack['i']}"
                    if key and key not in ids:missing.append(ack)
                    matches=[m for m in state.memories.values() if m.subject==expected_subject and
                             m.object==str(ack['i']) and m.user_id=='recovery' and m.session_id=='A']
                    if len(matches)!=1:bad.append(ack)
                    narrow=store.query('recovery','A',f"Record{ack['i']} value",entity=expected_subject,
                        record_access=False,top_k=100)
                    if not any(m['subject']==expected_subject for m in narrow['memories']):narrow_misses+=1
                    wide=store.query('recovery','A',f"Record{ack['i']} value",entity=expected_subject,
                        record_access=False,top_k=100,token_budget=200000,candidate_count=1000,
                        enable_semantic=False,enable_lexical=False)
                    if not any(m['subject']==expected_subject for m in wide['memories']):wide_misses+=1
                summaries.append({'trial':trial.name,'acknowledged':len(acks),'snapshot_count':len(ids),
                                  'authoritative_missing_ids':len(missing),'bad_exact_subject_rows':len(bad),
                                  'narrow_budget_query_misses':narrow_misses,'wide_structure_query_misses':wide_misses})
    output=ROOT/'验证结果'/'恢复判据复核.json'
    output.write_text(json.dumps({'source':str(source),'source_modified':False,'copy_only':True,'trials':summaries},
                                 ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summaries,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
