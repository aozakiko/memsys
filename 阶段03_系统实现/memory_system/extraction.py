"""Extraction only; conflict decisions always remain in the deterministic store."""
from __future__ import annotations

from datetime import datetime,timezone,timedelta
import json
import re
import urllib.request


class RuleExtractor:
    name = "bounded_chinese_temporal_rules_v3"

    def extract(self, text, user_id, now=None,context=None):
        now = now or datetime.now(timezone.utc).isoformat()
        clauses=[part.strip() for part in re.split(r'[，。；!?！？;\n]',text) if part.strip()]
        if len(clauses)>1:
            output=[]
            for part in clauses:
                # Ellipsis of the same first-person subject is supported only
                # for these explicit predicates, never for arbitrary names.
                if '我' in clauses[0] and re.match(r'(?:(?:现在|目前|以前|不再))*(?:住在|居住在)',part):
                    part='我'+part
                output.extend(self.extract(part,user_id,now,context=context))
            return output
        anchor=datetime.fromisoformat(str(now).replace('Z','+00:00'))
        if anchor.tzinfo is None:anchor=anchor.replace(tzinfo=timezone.utc)
        local=anchor.astimezone(timezone(timedelta(hours=8)))
        correction = bool(re.search(r"现在|目前|改为|更正|说错|不再|从今天起",text))
        temporal = {}
        uncertain=False
        dates=[]
        for token in re.finditer(r"\d{4}-\d{2}-\d{2}|(\d{4})年(\d{1,2})月(\d{1,2})日",text):
            dates.append(f'{int(token[1]):04d}-{int(token[2]):02d}-{int(token[3]):02d}' if token[1] else token[0])
        local_day=local.replace(hour=0,minute=0,second=0,microsecond=0)
        relative=[(local_day+timedelta(days=offset)).isoformat()
                  for word,offset in [('前天',-2),('昨天',-1),('今天',0),('明天',1),('后天',2)] if word in text]
        occurrences=set([date+'T00:00:00+08:00' for date in dates]+relative)
        if dates:
            temporal["valid_from"] = dates[0]+'T00:00:00+08:00'
            if len(dates)>1:
                temporal["valid_to"] = dates[1]+'T00:00:00+08:00'
        elif relative:
            temporal['valid_from']=relative[0]
        duration=re.search(r'(?:暂时|持续|未来)(\d{1,3})天',text)
        if duration:
            start=datetime.fromisoformat(temporal.get('valid_from',anchor.isoformat()))
            temporal['valid_from']=start.isoformat()
            temporal['valid_to']=(start+timedelta(days=int(duration.group(1)))).isoformat()
        elif '暂时' in text:
            uncertain=True  # No evidence for an end time; do not invent one.
        if any(word in text for word in ('以前','过去','曾经')) and not dates:
            uncertain=True
            correction=False
        match = re.match(r"(.+?)[—|](.+?)[—|](.+)",text)
        negated=False
        if match:
            subject,predicate,obj=(p.strip() for p in match.groups())
            kind="fact"
        else:
            patterns = [
                (r"我不再(?:住在|居住在)([^，。；!?！]+)","居住城市","fact",True),
                (r"我(?:(?:现在|目前|以前|从今天起|今天|昨天|明天|暂时))*(?:住在|居住在)([^，。；!?！]+)","居住城市","fact",False),
                (r"我叫([^，。；!?！]+)","姓名","fact",False),
                (r"我(?:更|最)?喜欢([^，。；!?！]+)","偏好","preference",False),
                (r"我对(.+?)不过敏","过敏史","fact",True),
                (r"我对([^不，。；!?！]+)过敏","过敏史","fact",False),
            ]
            for expression,predicate,kind,negated in patterns:
                match = re.search(expression,text)
                if match:
                    subject,obj=user_id,match.group(1).strip()
                    break
            else:
                return [{"content":text,"kind":"episode","subject":user_id,
                         "predicate":"经历","object":text,"topic":"一般经历",
                         "correction":False,"uncertain":uncertain,
                         "event_time":next(iter(occurrences)) if len(occurrences)==1 else None}]
        return [{"content":text,"kind":kind,"subject":subject,"predicate":predicate,
                 "object":obj,"correction":correction,"permanent":predicate=="过敏史" and not negated,
                 "negated":negated,
                 "importance":0.95 if predicate=="过敏史" else 0.5,"uncertain":uncertain,**temporal}]


class LocalModelExtractor:
    """Optional localhost Ollama /api/generate JSON extractor.

    Deliberately cannot emit conflict actions. The server does not auto-pull a
    model. Its factual output still needs validation/evaluation on held-out data.
    """
    name="optional_local_model_extractor"

    def __init__(self, base_url="http://127.0.0.1:11434",model="qwen2.5:3b"):
        from urllib.parse import urlparse
        if urlparse(base_url).hostname not in {"localhost","127.0.0.1","::1"}:
            raise ValueError("Only localhost model services are supported")
        self.url=base_url.rstrip("/")+"/api/generate"
        self.model=model

    def extract(self,text,user_id,now=None):
        prompt=("从用户文本抽取记忆，返回JSON对象，键memories为数组。每项只包含content、"
                "kind(fact/episode/preference)、subject、predicate、object、event_time、valid_from、valid_to、"
                "情节发生时间填event_time，事实有效区间填valid_from/valid_to，未知时间填null。"
                "importance(0到1)。不要判断替代、归档或删除。用户标识："+user_id+"。文本："+text)
        data=json.dumps({"model":self.model,"prompt":prompt,"format":"json","stream":False,
                         "options":{"temperature":0}}).encode("utf-8")
        req=urllib.request.Request(self.url,data,{"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=120) as response:
            value=json.loads(json.load(response)["response"])
        output=[]
        allowed={"content","kind","subject","predicate","object","event_time","valid_from","valid_to","importance"}
        for candidate in value.get("memories",[])[:20]:
            if not isinstance(candidate,dict):continue
            clean={k:v for k,v in candidate.items() if k in allowed and v is not None}
            # Rule-based temporal/correction signal, never model-supplied action.
            clean["correction"]=bool(re.search(r"现在|目前|改为|更正|说错|不再|从今天起",text))
            output.append(clean)
        return output
