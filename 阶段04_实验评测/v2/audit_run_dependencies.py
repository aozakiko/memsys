"""Sidecar audit; never overwrites an original run status or its source hashes."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,hashlib,json

RETRIEVAL={'store.py','vector.py','lexical.py','tokenization.py'}
UNUSED_ALLOWED={'extraction.py','generation.py'}

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
 result=json.loads((a.run/'summary.json').read_text(encoding='utf-8'))
 before=result['source_before'];after=result['source_after']
 changed={name for name in set(before)|set(after) if before.get(name)!=after.get(name)}
 runner=(a.run/'source_snapshot/run_v2.py').read_text(encoding='utf-8')
 calls={node.func.attr for node in ast.walk(ast.parse(runner)) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)}
 prohibited=calls&{'ingest','extract','generate','summarize'}
 eligible=bool(changed) and changed<=UNUSED_ALLOWED and not changed&RETRIEVAL and not prohibited
 audit=dict(audited_at_utc=datetime.now(timezone.utc).isoformat(),raw_status=result['status'],
  changed_modules=sorted(changed),retrieval_modules_unchanged=all(before.get(n)==after.get(n) for n in RETRIEVAL),
  no_extraction_generation_call_in_runner=not bool(prohibited),eligible_for_retrieval_analysis=eligible,
  analysis_status='retrieval_dependencies_unchanged' if eligible else 'requires_review',
  original_summary_sha256=hashlib.sha256((a.run/'summary.json').read_bytes()).hexdigest(),
  source_before=before,source_after=after,
  rationale='Only extraction/generation modules changed. This runner writes explicit structured events and calls retrieval; it never invokes their extraction/generation methods. Original provisional status retained; this is not a claim that the whole source tree was identical.')
 (a.run/'dependency_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in audit.items() if k not in {'source_before','source_after'}},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
