"""Copy original 19-check review; change its output destination only."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]
source=ROOT/'阶段04_实验评测/独立审查/review_behavior.py'
target=ROOT/'阶段03_系统实现/scripts/legacy_behavior_v2.py'
raw=source.read_bytes()
old="output=Path(__file__).parent/'独立行为审查结果.json'".encode('utf-8')
new="output=Path(__file__).resolve().parents[1]/'验证结果'/'兼容性19项_v2.json'".encode('utf-8')
assert raw.count(old)==1, 'Output expression drifted'
replacement=raw.replace(old,new)
target.write_bytes(replacement)
assert target.resolve().parents[2]==source.resolve().parents[2]
record=dict(source=str(source.relative_to(ROOT)),target=str(target.relative_to(ROOT)),
            source_sha256=hashlib.sha256(raw).hexdigest(),copied_sha256=hashlib.sha256(replacement).hexdigest(),
            only_change='Output expression redirects to stage03/验证结果/兼容性19项_v2.json',
            original_assertions_and_logic_unchanged=True)
out=ROOT/'阶段03_系统实现/验证结果/兼容性19项_v2_脚本来源.json'
out.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False,indent=2))
