"""Protocol checks: temporal cutoffs, user splitting and gold quarantine."""
from pathlib import Path
import hashlib,json

HERE=Path(__file__).resolve().parent
def rows(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').split('\n') if x.strip()]

def test_jsonl_unicode_separators_are_not_record_boundaries(tmp_path):
 from run_v2 import records
 path=tmp_path/'unicode.jsonl'
 expected=[{'content':'legal separator: \u2028 and \u0085 remain in one JSON string'}]
 path.write_text(json.dumps(expected[0],ensure_ascii=False)+'\n',encoding='utf-8')
 assert records(path)==expected

def test_campus_split_and_labels():
 groups=rows(HERE/'data/events.jsonl');queries=rows(HERE/'data/queries.public.jsonl');labels=rows(HERE/'data/labels.private.jsonl')
 assert {g['user_id'] for g in groups if g['split']=='dev'}.isdisjoint({g['user_id'] for g in groups if g['split']=='test'})
 lookup={g['group_id']:g for g in groups};qlookup={q['query_id']:q for q in queries}
 assert len(qlookup)==len(queries)==len(labels)==288
 for label in labels:
  q=qlookup[label['query_id']];g=lookup[q['group_id']]
  visible={e['event_id'] for e in g['events'][:q['after_event']]}
  assert set(label['evidence_events'])<=visible
  assert not {'evidence_events','expected','answer','forbidden_events'}&q.keys()
  assert q['split']==g['split']

def test_campus_hashes_match_frozen_manifest():
 manifest=json.loads((HERE/'data/manifest.json').read_text(encoding='utf-8'))
 for name,digest in manifest['files'].items():assert hashlib.sha256((HERE/'data'/name).read_bytes()).hexdigest()==digest

def test_public_annotation_quarantine_and_selection():
 for directory in (HERE/'public_prepared').iterdir():
  if not directory.is_dir():continue
  manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
  public=rows(directory/'events_queries.public.jsonl')
  source=json.loads(Path(manifest['source_file']).read_text(encoding='utf-8'))
  expected=sorted(source,key=lambda x:hashlib.sha256(x['question_id'].encode()).hexdigest())[:manifest['selected_questions']]
  assert [x['group_id'] for x in public]==[x['question_id'] for x in expected]
  def audit(value):
   if isinstance(value,dict):
    assert not {'has_answer','answer','answer_session_ids','answer_sessions'}&value.keys()
    for x in value.values():audit(x)
   elif isinstance(value,list):
    for x in value:audit(x)
  audit(public)
  for group in public:
   assert group['user_id'].startswith('public_')
   for event in group['events']:
    assert event['source_session'].startswith('s_') and len(event['source_session'])==18
    assert 'answer_' not in event['source_session']

