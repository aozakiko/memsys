"""Durable segmented storage, immutable snapshots and explainable memory policies.

Failure model: one writing process, an ordinary local filesystem honoring fsync,
process termination at arbitrary instructions. It does not claim distributed
consensus, storage-device failure tolerance or atomicity across remote services.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import asdict, dataclass, replace,field
from datetime import datetime,timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from types import MappingProxyType
import uuid
import zlib

from .extraction import RuleExtractor
from .vector import HashEmbedding, LocalEmbedding, LSHIndex, HNSWIndex, cosine, token_cost, tokenize
from .lexical import BM25Index
from .temporal import ValidityIndex
from .consolidation import supported_summary


class StorageCorruption(RuntimeError):
    pass


class WriterLocked(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")


def envelope(payload):
    return {"payload":payload,"sha256":hashlib.sha256(canonical(payload)).hexdigest()}


def checked(value):
    if not isinstance(value,dict) or "payload" not in value or "sha256" not in value:
        raise StorageCorruption("Missing checked-record envelope")
    if hashlib.sha256(canonical(value["payload"])).hexdigest()!=value["sha256"]:
        raise StorageCorruption("Record checksum mismatch")
    return value["payload"]


def stamp(value=None, default=None):
    if value is None:
        return time.time() if default is None else default
    if isinstance(value,(int,float)):
        value=float(value)
        if not math.isfinite(value):raise ValueError("Non-finite timestamp")
        return value
    dt=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    if dt.tzinfo is None:dt=dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def iso(value):
    return datetime.fromtimestamp(value,timezone.utc).isoformat() if value is not None else None


def normalize(text):
    return re.sub(r"\s+","",str(text)).lower()


@dataclass(frozen=True)
class Memory:
    id:str
    user_id:str
    session_id:str
    shared:bool
    kind:str
    subject:str
    predicate:str
    object:str
    content:str
    valid_from:float
    valid_to:float|None
    created_at:float
    updated_at:float
    last_access_at:float
    access_count:int=0
    access_history:tuple=()
    confidence:float=1.0
    importance:float=0.5
    status:str="active"
    permanent:bool=False
    protected:bool=False
    condition:str=""
    topic:str=""
    version:int=1
    replaces:tuple=()
    sources:tuple=()
    archive_ref:str|None=None
    summary_of:tuple=()
    embedding:tuple=()
    embedding_backend:str=""
    archived_status:str=""
    multi_valued:bool=False
    negated:bool=False
    event_time:float|None=None

    @classmethod
    def from_dict(cls,data):
        data=dict(data)
        for key in ["access_history","replaces","sources","summary_of","embedding"]:
            if key in data:data[key]=tuple(data[key])
        return cls(**data)

    def public(self):
        data=asdict(self)
        for key in ["valid_from","valid_to","created_at","updated_at","last_access_at","event_time"]:
            data[key]=iso(data[key])
        data["access_history"]=[iso(t) for t in self.access_history]
        return data


@dataclass(frozen=True)
class Snapshot:
    seq:int
    index_version:int
    memories:object
    events:tuple
    archive_cache:object=field(default_factory=lambda:MappingProxyType({}))
    _index_identity:object=field(default_factory=object,init=False,repr=False,compare=False)

    @property
    def sequence(self):return self.seq

    def _reuse_indexes_from(self, previous):
        # Internal snapshots may share derived indexes if visibility, content
        # and intervals did not change. A caller-created snapshot has its own key.
        object.__setattr__(self, "_index_identity", previous._index_identity)
        return self


class _WriterLock:
    def __init__(self,path):
        self.file=open(path,"a+b")
        if self.file.seek(0,2)==0:
            self.file.write(b"0");self.file.flush()
        self.file.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            raise WriterLocked("Another MemoryStore writer owns this directory") from exc

    def close(self):
        if self.file.closed:return
        self.file.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(self.file.fileno(),fcntl.LOCK_UN)
        self.file.close()


class MemoryStore:
    def __init__(self,path,*,segment_bytes=2_000_000,checkpoint_every=64,
                 vector_backend="hash",embedding_url=None,embedding_model="bge-m3",
                 extractor=None,summarizer=None,clock=None,lsh_tables=4,lsh_bits=10,event_limit=10000,
                 multi_value_predicates=None,embedder=None,embedding_model_path=None,
                 lexical_backend="bm25",default_tokenizer=None,ann_backend="lsh",
                 hnsw_m=16,ef_construction=100,ef_search=64,background_checkpoint=False):
        if ann_backend not in {"lsh","hnsw"}:
            raise ValueError("ann_backend must be lsh or hnsw")
        if ann_backend=="hnsw":
            if any(type(v) is not int or v<1 for v in (hnsw_m,ef_construction,ef_search)) or not 2<=hnsw_m<=512:
                raise ValueError("HNSW requires 2 <= M <= 512 and positive integer ef parameters")
            import faiss  # Check optional dependency before taking the writer lock.
        self.ann_backend=ann_backend
        self.hnsw_params=(hnsw_m,ef_construction,ef_search)
        if lexical_backend not in {"bm25","overlap"}:
            raise ValueError("lexical_backend must be bm25 or overlap")
        if embedder is None:
            if vector_backend=="hash":embedder=HashEmbedding()
            elif vector_backend=="local":
                embedder=LocalEmbedding(embedding_url or "http://127.0.0.1:11434",embedding_model)
            elif vector_backend=="transformers":
                if not embedding_model_path:raise ValueError("embedding_model_path is required")
                from .vector import TransformersEmbedding
                embedder=TransformersEmbedding(embedding_model_path)
            else:raise ValueError("vector_backend must be hash, local or transformers")
        if not callable(getattr(embedder,"encode",None)) or not getattr(embedder,"name",None):
            raise ValueError("embedder must expose name and encode(text)")
        self.path=Path(path)
        self.path.mkdir(parents=True,exist_ok=True)
        (self.path/"segments").mkdir(exist_ok=True)
        (self.path/"archive").mkdir(exist_ok=True)
        self._lock=_WriterLock(self.path/"writer.lock")
        self._mutex=threading.RLock()
        self._checkpoint_done=threading.Condition(self._mutex)
        self.background_checkpoint=bool(background_checkpoint)
        self._checkpoint_target=None
        self._checkpoint_error=None
        self._checkpoint_waiters=0
        self._rotate_segment=False
        self._closing=False
        self._index_mutex=threading.Lock()
        self.clock=clock or time.time
        self.segment_bytes=max(128,int(segment_bytes))
        self.checkpoint_every=int(checkpoint_every)
        self.event_limit=max(100,int(event_limit))
        self.lsh_tables=int(lsh_tables);self.lsh_bits=int(lsh_bits)
        self.embedder=embedder
        self.lexical_backend=lexical_backend
        self.default_tokenizer=default_tokenizer
        self.extractor=extractor or RuleExtractor()
        self.summarizer=summarizer
        self.multi_value_predicates=set(multi_value_predicates if multi_value_predicates is not None else
            {"技能","掌握技能","选修课程","课程","兴趣","兴趣爱好","偏好","skill","course"})
        self._vector_cache={}
        self._index_cache={}
        self._lexical_cache={}
        self._entity_cache={}
        self._temporal_cache=OrderedDict()
        self._write_lookup=defaultdict(set)
        self._working=defaultdict(lambda:deque(maxlen=32))
        self._closed=False
        self._failed=False
        self._last_checkpoint=0
        self.recovery_seconds=0.0
        try:
            self._state=self._recover()
            for memory in self._state.memories.values():
                self._write_lookup[self._write_key(memory)].add(memory.id)
        except Exception:
            self._lock.close();raise

    def _assert_open(self):
        if self._closed or self._closing:raise RuntimeError("MemoryStore is closed")
        if self._checkpoint_error is not None:
            raise RuntimeError("Background checkpoint failed; close and reopen to recover") from self._checkpoint_error
        if self._failed:raise RuntimeError("MemoryStore has an uncertain I/O failure; close and reopen to recover")

    def _failpoint(self,name):
        if os.environ.get("MEMORY_SYSTEM_CRASH_AT")==name:
            os._exit(77)

    def _append(self,path,value):
        with open(path,"ab") as f:
            f.write(canonical(value)+b"\n");f.flush();os.fsync(f.fileno())

    def _atomic_raw(self,path,raw):
        temp=path.with_suffix(path.suffix+".tmp")
        with open(temp,"wb") as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        self._replace(temp,path)

    @staticmethod
    def _replace(temp,path):
        # Short-lived sharing conflicts on Windows can block an atomic rename.
        for attempt in range(5):
            try:
                os.replace(temp,path)
                break
            except PermissionError as exc:
                if getattr(exc,"winerror",None) not in (5,32,33) or attempt==4:
                    raise
                time.sleep(.01*2**attempt)
        if os.name!="nt":
            descriptor=os.open(str(path.parent),os.O_RDONLY)
            try:os.fsync(descriptor)
            finally:os.close(descriptor)

    def _read_records(self,path):
        if not path.exists():return []
        lines=path.read_bytes().splitlines(keepends=True)
        output=[]
        for i,line in enumerate(lines):
            try:
                value=json.loads(line)
            except (ValueError,UnicodeDecodeError) as exc:
                if i==len(lines)-1 and not line.endswith(b"\n"):
                    with open(path,"r+b") as f:
                        f.truncate(sum(len(part) for part in lines[:i]));f.flush();os.fsync(f.fileno())
                    break # Torn tail, never acknowledge a partial JSON record.
                raise StorageCorruption(f"Malformed interior record in {path.name}") from exc
            output.append(checked(value))
            if i==len(lines)-1 and not line.endswith(b"\n"):
                # A complete durable JSON transaction may lose only its final
                # delimiter. Repair it before allowing another append.
                with open(path,"ab") as f:f.write(b"\n");f.flush();os.fsync(f.fileno())
        return output

    def _recover(self):
        started=time.perf_counter()
        checkpoint=self.path/"checkpoint.json"
        seq=0;generation=0;records={};events=[]
        if checkpoint.exists():
            try:data=checked(json.loads(checkpoint.read_bytes()))
            except Exception as exc:raise StorageCorruption("Checkpoint cannot be verified; preserve files for inspection") from exc
            if data.get("format")!=1:raise StorageCorruption("Unsupported checkpoint format")
            seq=int(data["seq"]);generation=int(data.get("index_version",0))
            records={m["id"]:Memory.from_dict(m) for m in data["memories"]}
            events=list(data.get("events",[]));self._last_checkpoint=seq
        transactions={}
        for path in sorted((self.path/"segments").glob("segment-*.jsonl"))+[self.path/"wal.jsonl"]:
            for transaction in self._read_records(path):
                n=int(transaction["seq"])
                if n<=seq:continue
                if n in transactions and canonical(transactions[n])!=canonical(transaction):
                    raise StorageCorruption(f"Conflicting copies of transaction {n}")
                transactions[n]=transaction
        for n,transaction in sorted(transactions.items()):
            if n!=seq+1:raise StorageCorruption(f"Transaction sequence gap: expected {seq+1}, got {n}")
            for key in transaction.get("deleted",[]):records.pop(key,None)
            for item in transaction.get("changes",[]):records[item["id"]]=Memory.from_dict(item)
            events.extend(transaction.get("events",[]))
            generation+=int(transaction.get("index_changed",True));seq=n
        # Validate archive files before making a supposedly recovered state visible.
        for memory in records.values():
            if memory.status=="archived":self._archive_load(memory)
        state=Snapshot(seq,generation,MappingProxyType(records),
                       tuple(MappingProxyType(e) for e in events[-self.event_limit:]))
        self.recovery_seconds=time.perf_counter()-started
        return state

    def _commit(self,changes=(),events=(),deleted=(),index_changed=True):
        try:
            return self._commit_impl(changes,events,deleted,index_changed)
        except OSError:
            # A persisted WAL may exist although publication never happened.
            # Reusing the old sequence would create conflicting transactions.
            self._failed=True
            raise

    def _commit_impl(self,changes=(),events=(),deleted=(),index_changed=True):
        self._assert_open()
        with self._mutex:
            previous=self._state
            transaction={"seq":previous.seq+1,"changes":[asdict(m) for m in changes],
                         "events":list(events),"deleted":list(deleted),"index_changed":bool(index_changed)}
            record=envelope(transaction)
            self._append(self.path/"wal.jsonl",record)
            self._failpoint("after_wal_fsync")
            segments=sorted((self.path/"segments").glob("segment-*.jsonl"))
            if segments and not self._rotate_segment and segments[-1].stat().st_size<self.segment_bytes:
                segment=segments[-1]
            else:
                number=int(segments[-1].stem.split("-")[-1])+1 if segments else previous.seq+1
                segment=self.path/"segments"/f"segment-{number:012d}.jsonl"
            self._append(segment,record)
            self._rotate_segment=False
            self._failpoint("after_segment_fsync")
            data=dict(previous.memories)
            for key in deleted:data.pop(key,None)
            for memory in changes:data[memory.id]=memory
            eventlist=list(previous.events)+[MappingProxyType(dict(e)) for e in events]
            state=Snapshot(transaction["seq"],previous.index_version+int(index_changed),
                           MappingProxyType(data),tuple(eventlist[-self.event_limit:]))
            self._state=state if index_changed else state._reuse_indexes_from(previous)
            for key in deleted:
                old=previous.memories.get(key)
                if old is not None:self._write_lookup[self._write_key(old)].discard(key)
            for memory in changes:
                old=previous.memories.get(memory.id)
                if old is not None:self._write_lookup[self._write_key(old)].discard(old.id)
                self._write_lookup[self._write_key(memory)].add(memory.id)
            self._failpoint("after_publish")
            if (not self._checkpoint_waiters and self.checkpoint_every>0
                    and self._state.seq-self._last_checkpoint>=self.checkpoint_every):
                if not self.background_checkpoint:
                    self.checkpoint()
                elif self._checkpoint_target is None:
                    self._start_checkpoint()
            return self._state.seq

    def snapshot(self,include_archived=True):
        self._assert_open()
        with self._mutex:
            state=self._state
            if not include_archived:return state
            cache={m.id:Memory.from_dict(self._archive_load(m)) for m in state.memories.values()
                   if m.status=="archived"}
            return replace(state,archive_cache=MappingProxyType(cache))._reuse_indexes_from(state)

    def _stage_checkpoint(self,state):
        # Write the same sorted, checksummed JSON as envelope(body), in chunks.
        # Frozen records need neither a deepcopy of each embedding nor a second
        # encoding of the full payload. Only the checkpoint writer owns this file.
        temp=self.path/"checkpoint.json.tmp"
        digest=hashlib.sha256()
        with temp.open("wb") as f:
            def emit(raw):
                digest.update(raw)
                f.write(raw)
            f.write(b'{"payload":')
            emit(b'{"events":'+canonical([dict(e) for e in state.events]))
            emit(b',"format":1,"index_version":'+canonical(state.index_version)+b',"memories":[')
            records=iter(state.memories.values())
            for i in range(0,len(state.memories),256):
                if i:emit(b',')
                chunk=[vars(next(records)) for _ in range(min(256,len(state.memories)-i))]
                emit(canonical(chunk)[1:-1])
            emit(b'],"seq":'+canonical(state.seq)+b'}')
            f.write(b',"sha256":"'+digest.hexdigest().encode("ascii")+b'"}')
            f.flush()
            os.fsync(f.fileno())
        self._failpoint("checkpoint_before_replace")
        return temp

    def _checkpoint_cut(self):
        # Called under the writer lock. All later writes start a new segment.
        wal=self.path/"wal.jsonl"
        segments=tuple((self.path/"segments").glob("segment-*.jsonl"))
        self._rotate_segment=True
        return self._state,segments,wal.stat().st_size if wal.exists() else 0

    def _publish_checkpoint(self,cut,temp):
        state,segments,offset=cut
        self._replace(temp,self.path/"checkpoint.json")
        self._failpoint("checkpoint_after_replace")
        for segment in segments:
            segment.unlink()
        self._failpoint("checkpoint_after_segments")
        wal=self.path/"wal.jsonl"
        tail=b""
        if self._state.seq>state.seq:
            with wal.open("rb") as f:
                f.seek(offset)
                tail=f.read()
            if not tail:
                raise StorageCorruption("Missing post-checkpoint WAL")
        self._atomic_raw(wal,tail)
        self._failpoint("checkpoint_after_wal")
        self._last_checkpoint=state.seq
        return {"seq":state.seq,"memories":len(state.memories)}

    def _start_checkpoint(self):
        cut=self._checkpoint_cut()
        self._checkpoint_target=cut[0].seq
        try:
            threading.Thread(target=self._save_background,args=(cut,),
                             name="memory-checkpoint",daemon=True).start()
        except Exception:
            self._checkpoint_target=None
            self._failed=True
            raise

    def _save_background(self,cut):
        try:
            while True:
                temp=self._stage_checkpoint(cut[0])
                with self._mutex:
                    if not self._failed:
                        self._publish_checkpoint(cut,temp)
                    if (self._failed or self._closing or self._checkpoint_waiters or self.checkpoint_every<=0
                            or self._state.seq-self._last_checkpoint<self.checkpoint_every):
                        self._checkpoint_target=None
                        self._checkpoint_done.notify_all()
                        return
                    # Coalesce missed periods into the newest committed view.
                    cut=self._checkpoint_cut()
                    self._checkpoint_target=cut[0].seq
        except BaseException as exc:
            with self._mutex:
                self._checkpoint_error=exc
                self._failed=True
                self._checkpoint_target=None
                self._checkpoint_done.notify_all()

    def _drain_checkpoint(self):
        self._checkpoint_waiters+=1
        try:
            self._checkpoint_done.wait_for(lambda:self._checkpoint_target is None)
        finally:
            self._checkpoint_waiters-=1

    def wait_for_checkpoint(self,timeout=None):
        """Wait for scheduled work only; checkpoint() also saves unscheduled writes."""
        with self._mutex:
            if not self._checkpoint_done.wait_for(lambda:self._checkpoint_target is None,timeout):
                raise TimeoutError("Checkpoint still in progress")
            self._assert_open()
            return self._last_checkpoint

    def checkpoint(self):
        with self._mutex:
            self._drain_checkpoint()
            self._assert_open()
            return self._save_current()

    def _save_current(self):
        try:
            cut=self._checkpoint_cut()
            return self._publish_checkpoint(cut,self._stage_checkpoint(cut[0]))
        except Exception:
            self._failed=True
            raise

    def close(self):
        with self._mutex:
            if self._closing:
                self._checkpoint_done.wait_for(lambda:self._closed)
                return
            self._closing=True
            try:
                self._drain_checkpoint()
                if self._checkpoint_error is not None:
                    raise RuntimeError("Background checkpoint failed") from self._checkpoint_error
                if not self._failed:
                    self._save_current()
            finally:
                self._closed=True
                self._working.clear()
                self._lock.close()
                self._checkpoint_done.notify_all()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    @staticmethod
    def _write_key(memory):
        return (memory.user_id,"" if memory.shared else memory.session_id,memory.shared,memory.kind,
                normalize(memory.subject),normalize(memory.predicate),memory.condition)

    @staticmethod
    def _same_partition(memory,user_id,session_id,shared):
        return memory.user_id==user_id and memory.shared==shared and (shared or memory.session_id==session_id)

    @staticmethod
    def _accessible(memory,user_id,session_id):
        return memory.user_id==user_id and (memory.shared or memory.session_id==session_id)

    @staticmethod
    def _overlap(a,b):
        a_end = math.inf if a.valid_to is None else a.valid_to
        b_end = math.inf if b.valid_to is None else b.valid_to
        return max(a.valid_from, b.valid_from) < min(a_end, b_end)

    @staticmethod
    def _event(memory,kind,now,**detail):
        if memory.event_time is not None:
            detail["event_time"]=iso(memory.event_time)
        return {"memory_id":memory.id,"user_id":memory.user_id,"session_id":memory.session_id,
                "shared":memory.shared,"event":kind,"at":iso(now),**detail}

    def write(self,user_id,session_id,content,*,kind="fact",subject="",predicate="",object="",
              valid_from=None,valid_to=None,shared=False,correction=False,permanent=False,
              protected=False,importance=0.5,confidence=1.0,topic="",condition="",now=None,
              deduplicate=True,resolve_conflicts=True,semantic_dedup=False,multi_valued=None,negated=False,
              uncertain=False,event_time=None):
        prepared=self._prepare_write(user_id,session_id,content,kind=kind,subject=subject,
            predicate=predicate,object=object,valid_from=valid_from,valid_to=valid_to,shared=shared,
            correction=correction,permanent=permanent,protected=protected,importance=importance,
            confidence=confidence,topic=topic,condition=condition,now=now,deduplicate=deduplicate,
            resolve_conflicts=resolve_conflicts,semantic_dedup=semantic_dedup,multi_valued=multi_valued,
            negated=negated,uncertain=uncertain,event_time=event_time)
        return self._commit_writes([prepared])[1][0]

    def _prepare_write(self,user_id,session_id,content,*,kind="fact",subject="",predicate="",object="",
                       valid_from=None,valid_to=None,shared=False,correction=False,permanent=False,
                       protected=False,importance=0.5,confidence=1.0,topic="",condition="",now=None,
                       deduplicate=True,resolve_conflicts=True,semantic_dedup=False,multi_valued=None,
                       negated=False,uncertain=False,event_time=None):
        self._assert_open()
        if not user_id or not session_id:raise ValueError("user_id and session_id are required")
        if kind in {"facts","episodes","preferences"}:kind=kind.rstrip("s")
        if kind not in {"fact","episode","preference","summary"}:raise ValueError("Invalid memory kind")
        if not isinstance(content,str) or not content.strip():raise ValueError("Non-empty content required")
        if len(content.encode("utf-8"))>1_000_000:raise ValueError("Content is too large")
        if not (0<=float(importance)<=1 and 0<=float(confidence)<=1):raise ValueError("Scores must be in [0,1]")
        created=stamp(now if now is not None else self.clock())
        start=stamp(valid_from,default=created)
        end=stamp(valid_to) if valid_to is not None else None
        if end is not None and end<=start:raise ValueError("valid_to must be after valid_from")
        if isinstance(event_time,bool):raise ValueError("event_time must be an ISO date/time or timestamp")
        occurred=stamp(event_time) if event_time is not None else None
        correction=bool(correction or re.search(r"现在|目前|改为|更正|说错|不再|从今天起",content))
        subject=str(subject or user_id);predicate=str(predicate or "记忆");object=str(object or content)
        memory=Memory(id=uuid.uuid4().hex,user_id=str(user_id),session_id=str(session_id),shared=bool(shared),
            kind=kind,subject=subject,predicate=predicate,object=object,content=content,
            valid_from=start,valid_to=end,created_at=created,updated_at=created,last_access_at=created,
            confidence=float(confidence),importance=float(importance),permanent=bool(permanent),
            protected=bool(protected),topic=str(topic),condition=str(condition),sources=(str(session_id),),
            event_time=occurred)
        memory=replace(memory,embedding=self._vector(content),embedding_backend=self.embedder.name)
        memory=replace(memory,multi_valued=(predicate in self.multi_value_predicates if multi_valued is None else bool(multi_valued)),
                       negated=bool(negated),status="pending" if uncertain else "active")
        return memory,correction,deduplicate,resolve_conflicts,semantic_dedup,(valid_from is not None or valid_to is not None)

    def _plan_write(self,aligned,memory,correction,deduplicate,resolve_conflicts,semantic_dedup,explicit_interval):
        created=memory.created_at
        start,end=memory.valid_from,memory.valid_to
        obj=normalize(memory.object)
        uncertain=memory.status=="pending"
        # A scheduled replacement can leave its predecessor valid for days.
        existing=[m for m in aligned if m.status=="active" or
                  (m.status=="superseded" and m.valid_to is not None and m.valid_to>created)]
        if deduplicate and not uncertain:
            for old in existing:
                if old.negated!=memory.negated:continue
                # Repeated episodes with different or unknown occurrence times
                # must not collapse into a single dated event.
                if memory.kind=="episode" and old.event_time!=memory.event_time:continue
                current_at_write=(old.valid_from<=created and (old.valid_to is None or created<old.valid_to))
                interval_match=(not explicit_interval and current_at_write) or (old.valid_from==start and old.valid_to==end)
                if not interval_match:continue
                equal=normalize(old.object)==obj
                if not equal and semantic_dedup:
                    equal=cosine(self._vector(old.content),memory.embedding)>=0.97
                if equal:
                    updated=replace(old,updated_at=created,last_access_at=created,access_count=old.access_count+1,
                                    access_history=(*old.access_history,created)[-2:],
                                    sources=tuple(dict.fromkeys((*old.sources,memory.session_id))),
                                    event_time=old.event_time if old.event_time is not None else memory.event_time)
                    return updated,"duplicate",[updated],[self._event(updated,"confirmed_duplicate",created)]
        changes=[];events=[];replaced=[];ambiguous=False
        if resolve_conflicts and not uncertain and memory.kind in {"fact","preference"}:
            archived={m.id:m for m in aligned if m.status=="archived"}
            for old in existing+[self._materialize(m) for m in archived.values()]:
                same_object=normalize(old.object)==obj
                if (memory.multi_valued or old.multi_valued) and not (same_object and old.negated!=memory.negated):continue
                if memory.negated and not same_object:continue
                if (same_object and old.negated==memory.negated) or not self._overlap(old,memory):continue
                if correction:
                    closing=max(old.valid_from,start)
                    if old.id in archived:
                        updated=replace(archived[old.id],archived_status="superseded",valid_to=closing,updated_at=created)
                    else:
                        updated=replace(old,status="superseded",valid_to=closing,updated_at=created)
                    changes.append(updated);replaced.append(old.id)
                    events.append(self._event(old,"superseded",created,replacement_id=memory.id))
                else:
                    ambiguous=True
        if ambiguous:
            memory=replace(memory,status="pending")
        if replaced:
            memory=replace(memory,replaces=tuple(replaced),version=max(m.version for m in changes)+1)
        changes.append(memory)
        action=("pending_extraction" if uncertain else "pending_conflict" if ambiguous else
                "updated" if replaced else "inserted")
        events.append(self._event(memory,action,created))
        return memory,action,changes,events

    def _commit_writes(self,prepared):
        with self._mutex:
            self._assert_open()
            if not prepared:return self._state.seq,[]
            # Keep only touched records in the overlay. Later candidates see
            # earlier changes through the existing derived writer index.
            pending={};by_key=defaultdict(dict);events=[];actions=[]
            for memory,*policy in prepared:
                key=self._write_key(memory)
                staged=by_key[key]
                aligned=[self._state.memories[mid] for mid in self._write_lookup.get(key,()) if mid not in staged]
                aligned.extend(staged.values())
                evidence,action,changes,new_events=self._plan_write(aligned,memory,*policy)
                for changed in changes:
                    staged[changed.id]=changed
                    pending[changed.id]=changed
                actions.append((evidence.id,action))
                events.extend(new_events)
            # Validate result serialization before committing anything durable.
            results=[{"id":mid,"memory_id":mid,"action":action,"memory":pending[mid].public()}
                     for mid,action in actions]
            seq=self._commit(pending.values(),events,index_changed=any(a!="duplicate" for _,a in actions))
            for memory,*_ in prepared:
                self._working[(memory.user_id,memory.session_id)].append(memory.content)
            for result in results:result["seq"]=seq
            return seq,results

    def ingest(self,user_id,session_id,text,**options):
        self._assert_open()
        if not user_id or not session_id:raise ValueError("user_id and session_id are required")
        if not isinstance(text,str) or not text.strip():raise ValueError("Non-empty content required")
        now=options.get("now")
        now=iso(stamp(now if now is not None else self.clock()))
        options["now"]=now
        parameters=inspect.signature(self.extractor.extract).parameters
        with self._mutex:
            context={"context":tuple(self._working.get((str(user_id),str(session_id)),()))} if "context" in parameters else {}
        candidates=self.extractor.extract(text,user_id,now,**context)
        prepared=[]
        allowed={"kind","subject","predicate","object","valid_from","valid_to","event_time","correction",
                 "importance","confidence","topic","condition","permanent","protected","multi_valued","negated"}
        for candidate in candidates:
            candidate=dict(candidate)
            content=candidate.pop("content",text)
            fields={k:v for k,v in candidate.items() if k in allowed}
            # The model proposes confidence; this deterministic admission rule
            # cannot invalidate an established fact with an uncertain candidate.
            fields["uncertain"]=bool(candidate.get("uncertain",False) or float(fields.get("confidence",1))<.5)
            fields.update(options)
            prepared.append(self._prepare_write(user_id,session_id,content,**fields))
        seq,results=self._commit_writes(prepared)
        return {"extractor":self.extractor.name,"seq":seq,"results":results}

    def _vector(self,text,query=False):
        key=(self.embedder.name,bool(query),hashlib.sha256(text.encode("utf-8")).hexdigest())
        if key not in self._vector_cache:
            method=getattr(self.embedder,"encode_query",self.embedder.encode) if query else self.embedder.encode
            self._vector_cache[key]=tuple(method(text))
        return self._vector_cache[key]

    def precompute_embeddings(self,texts):
        """Batch document encoding only; it performs no durable memory writes."""
        self._assert_open()
        unique=list(dict.fromkeys(str(t) for t in texts))
        missing=[t for t in unique if (self.embedder.name,False,hashlib.sha256(t.encode("utf-8")).hexdigest())
                 not in self._vector_cache]
        if missing:
            method=getattr(self.embedder,"encode_many",None)
            values=method(missing) if method else [self.embedder.encode(t) for t in missing]
            if len(values)!=len(missing):raise ValueError("Embedding batch length mismatch")
            for text,vector in zip(missing,values):
                self._vector_cache[(self.embedder.name,False,hashlib.sha256(text.encode("utf-8")).hexdigest())]=tuple(vector)
        return {"documents":len(unique),"encoded":len(missing),"embedding_backend":self.embedder.name}

    def _structure_scores(self,state,user_id,session_id,include_archived,records,text,entity,hops):
        # Bound the cache to one scope. Edges only store immutable IDs and endpoints.
        key=(state._index_identity,user_id,session_id,include_archived)
        with self._index_mutex:
            if key not in self._entity_cache:
                edges=defaultdict(list)
                for m in state.memories.values():
                    if m.kind not in {"fact","summary"} or not self._accessible(m,user_id,session_id):
                        continue
                    if m.status=="archived" and include_archived:
                        m=self._materialize(m,state)
                    if m.status not in {"active","superseded"}:
                        continue
                    a,b=normalize(m.subject),normalize(m.object)
                    if a and b:
                        edges[a].append((m.id,b))
                        if a!=b:edges[b].append((m.id,a))
                self._entity_cache={key:dict(edges)}
            edges=self._entity_cache[key]
        query=normalize(text)
        frontier={normalize(entity)} if entity else {x for x in edges if x in query}
        visited=set(frontier)
        scores={}
        for depth in range(min(2,int(hops))):
            following=set()
            for source in frontier:
                for mid,target in edges.get(source,()):
                    # Filter before expanding: expired edges cannot bridge two visible nodes.
                    if mid in records:
                        scores.setdefault(mid,1/(depth+1))
                        following.add(target)
            frontier=following-visited
            if not frontier:break
            visited.update(frontier)
        return scores

    def _get_lexical_index(self,state,user_id,session_id,include_archived=False):
        key=(state._index_identity,user_id,session_id,bool(include_archived))
        with self._index_mutex:
            if key not in self._lexical_cache:
                docs={m.id:" ".join((self._materialize(m,state).content,m.subject,m.predicate,m.object))
                      for m in state.memories.values() if self._accessible(m,user_id,session_id)
                      and (m.status in {"active","superseded"} or include_archived and m.status=="archived")}
                self._lexical_cache={key:BM25Index(docs)}
            return self._lexical_cache[key]

    def _build_index(self,vectors):
        if self.ann_backend=="hnsw":
            return HNSWIndex(vectors,*self.hnsw_params)
        return LSHIndex(vectors,self.lsh_tables,self.lsh_bits)

    def _get_index(self,state,user_id,session_id):
        key=(state._index_identity,user_id,session_id)
        with self._index_mutex:
            if key not in self._index_cache:
                vectors={m.id:(m.embedding if m.embedding and m.embedding_backend==self.embedder.name else self._vector(m.content))
                         for m in state.memories.values()
                         if self._accessible(m,user_id,session_id) and m.status in {"active","superseded"}}
                index=self._build_index(vectors)
                self._index_cache={key:index} # Bound derived cache generations.
            return self._index_cache[key]

    def _get_temporal_index(self,state):
        key=state._index_identity
        with self._index_mutex:
            index=self._temporal_cache.get(key)
            if index is None:
                index=ValidityIndex(state.memories.values())
                self._temporal_cache[key]=index
                if len(self._temporal_cache)>4:self._temporal_cache.popitem(last=False)
            else:
                self._temporal_cache.move_to_end(key)
            return index

    def _eligible_records(self,state,user_id,session_id,instant,historical,include_archived,backend):
        if backend=="indexed":
            groups=tuple(self._get_temporal_index(state).visible_groups(
                user_id,session_id,instant,historical=historical,include_archived=include_archived))
            # Every ID occurs in at most one posting; only an unfiltered
            # posting returns a tuple. Keep access metadata from this snapshot.
            if (all(isinstance(group,tuple) for group in groups)
                    and sum(map(len,groups))==len(state.memories)):
                return state.memories
            return {mid:state.memories[mid] for group in groups for mid in group}
        records={}
        for memory in state.memories.values():
            if not self._accessible(memory,user_id,session_id):continue
            allowed_status=(memory.status=="active" or historical and memory.status=="superseded"
                            or include_archived and memory.status=="archived")
            if allowed_status and memory.valid_from<=instant and (memory.valid_to is None or instant<memory.valid_to):
                records[memory.id]=memory
        return records

    @staticmethod
    def _decay(memory,now,half_life_days=30,decay_mode="half_life"):
        if memory.permanent:return 1.0
        age=max(0,now-memory.updated_at)
        period=max(1,float(half_life_days)*86400)
        if decay_mode=="half_life":return 0.5**(age/period)
        if decay_mode=="exponential":return math.exp(-age/period)
        raise ValueError("decay_mode must be half_life or exponential")

    def query(self,user_id,session_id,text,*,as_of=None,top_k=8,token_budget=1000,entity=None,
              hops=2,weights=(0.55,0.2,0.15,0.1),include_archived=False,record_access=True,
              enable_semantic=True,enable_lexical=True,enable_structure=True,enable_mmr=True,
              semantic=None,lexical=None,structure=None,mmr=None,candidate_count=40,
              half_life_days=30,decay_mode="half_life",exact_fallback=True,tokenizer=None,
              mmr_lambda=0.75,now=None,snapshot=None,temporal_backend="indexed",route_weight=0.0,min_evidence=None):
        started=time.perf_counter();self._assert_open()
        tokenizer=tokenizer if tokenizer is not None else self.default_tokenizer
        if semantic is not None:enable_semantic=semantic
        if lexical is not None:enable_lexical=lexical
        if structure is not None:enable_structure=structure
        if mmr is not None:enable_mmr=mmr
        if len(weights)!=4 or any(not math.isfinite(float(w)) or w<0 for w in weights) or sum(weights)<=0:
            raise ValueError("Four finite non-negative weights required")
        if not isinstance(route_weight,(int,float)) or not 0<=route_weight<=1:
            raise ValueError("route_weight must be in [0,1]")
        if min_evidence is not None and (not isinstance(min_evidence,(int,float)) or not 0<=min_evidence<=1):
            raise ValueError("min_evidence must be in [0,1] or None")
        if top_k<0 or token_budget<0:raise ValueError("Non-negative limits required")
        if temporal_backend not in {"indexed","scan"}:raise ValueError("temporal_backend must be indexed or scan")
        weights=tuple(w/sum(weights) for w in weights)
        state=snapshot or self.snapshot(include_archived=include_archived) # Captured once for the entire query.
        now=stamp(now,default=self.clock())
        instant=stamp(as_of,default=now)
        eligibility_started=time.perf_counter()
        records=self._eligible_records(state,user_id,session_id,instant,True,include_archived,temporal_backend)
        temporal_diagnostics={"backend":temporal_backend,"eligible_records":len(records),
                              "latency_ms":(time.perf_counter()-eligibility_started)*1000}
        index=self._get_index(state,user_id,session_id)
        if include_archived and enable_semantic:
            vectors=dict(index.vectors)
            for key,m in records.items():
                if m.status=="archived":
                    original=self._materialize(m,state)
                    vectors[key]=(original.embedding if original.embedding_backend==self.embedder.name
                                  and original.embedding else self._vector(original.content))
            index=self._build_index(vectors)
        query_vector=self._vector(text,query=True)
        semantic_scores={};lexical_scores={};structure_scores={};diagnostics={}
        # A full view includes all index entries, including materialized archives.
        allowed = None if records is state.memories else set(records)
        if enable_semantic:
            semantic_scores,diagnostics=index.search(query_vector,allowed,
                                                      candidate_count,exact_fallback)
            semantic_scores=dict(semantic_scores)
        query_terms=set(tokenize(text))
        lexical_diagnostics={"backend":self.lexical_backend}
        if enable_lexical and self.lexical_backend=="bm25":
            lexical_index=self._get_lexical_index(state,user_id,session_id,include_archived)
            lexical_scores=dict(lexical_index.search(text,allowed=allowed,count=candidate_count))
            lexical_diagnostics=lexical_index.diagnostics()
        elif enable_lexical:
            for key,m in records.items():
                content=self._materialize(m,state).content
                terms=Counter(tokenize(content+" "+m.subject+" "+m.predicate+" "+m.object))
                overlap=query_terms&terms.keys()
                if overlap:
                    # Explicit lexical score, deliberately not labelled full BM25.
                    lexical_scores[key]=sum(min(2,terms[t]) for t in overlap)/(2*max(1,len(query_terms)))
            lexical_scores=dict(sorted(lexical_scores.items(),key=lambda p:(-p[1],p[0]))[:candidate_count])
        if enable_structure:
            structure_scores=self._structure_scores(state,user_id,session_id,include_archived,
                                                    records,text,entity,hops)
            structure_scores=dict(sorted(structure_scores.items(),key=lambda p:(-p[1],p[0]))[:candidate_count])
        candidates=set(semantic_scores)|set(lexical_scores)|set(structure_scores)
        ranking_diagnostics=None
        experimental=route_weight>0 or min_evidence is not None
        if experimental:
            best_lexical=max(lexical_scores.values(),default=0.0)
            identifiers={term for term in query_terms if term.isascii() and
                         any(c.isalpha() for c in term) and any(c.isdigit() for c in term)}
            strongest=0.0
        scores={}
        access_max=max([m.access_count for m in records.values()]+[1])
        for key in candidates:
            m=records[key]
            vector=index.vectors.get(key) or self._vector(self._materialize(m,state).content)
            related=max(0.0,cosine(query_vector,vector))
            # Purely unrelated ANN results must not be inserted simply because
            # importance/recency are high: keep evidence relevance explicit.
            if related<=0 and key not in lexical_scores and key not in structure_scores:continue
            if experimental:
                lexical_support=coverage=0.0
                if key in lexical_scores:
                    hits=set()
                    if identifiers or min_evidence is not None:
                        content=self._materialize(m,state).content
                        hits=query_terms.intersection(tokenize(" ".join((content,m.subject,m.predicate,m.object))))
                    exact_id=not identifiers.isdisjoint(hits)
                    lexical_support=1.0 if exact_id else 0.85*lexical_scores[key]/best_lexical
                    coverage=1.0 if exact_id else len(hits)/max(1,len(query_terms))
                if min_evidence is not None:
                    # A graph path can rank evidence but is not direct support for the query.
                    strongest=max(strongest,min(1.0,related) if key in semantic_scores else 0.0,coverage)
                if route_weight:
                    support=max(lexical_support,structure_scores.get(key,0.0))
                    related=(1.0-route_weight)*min(1.0,related)+route_weight*support
            access=math.log1p(m.access_count)/math.log1p(access_max)
            recency=self._decay(m,now,half_life_days,decay_mode)
            components=(related,m.importance,recency,access)
            scores[key]=(sum(a*b for a,b in zip(weights,components)),components)
        if experimental:
            blocked=min_evidence is not None and strongest<min_evidence
            if blocked:scores.clear()
            ranking_diagnostics={"route_weight":route_weight,"min_evidence":min_evidence,
                                 "max_direct_evidence":strongest if min_evidence is not None else None,
                                 "evidence_gate_blocked":blocked}
        selected=[];package=[];used=token_cost([] ,tokenizer)
        while scores and len(selected)<top_k:
            def make_item(key):
                score,components=scores[key]
                m=self._materialize(records[key],state)
                return {"id":key,"content":m.content,"kind":m.kind,"subject":m.subject,
                  "predicate":m.predicate,"object":m.object,"valid_from":iso(m.valid_from),
                  "valid_to":iso(m.valid_to),"version":m.version,"sources":list(m.sources),
                  "negated":m.negated,"event_time":iso(m.event_time),
                  **({"summary_of":list(m.summary_of)} if m.summary_of else {}),
                  "score":round(score,8),"score_components":{"relevance":components[0],
                     "importance":components[1],"recency":components[2],"access":components[3]},
                  "routes":[name for name,mapping in [("vector",semantic_scores),("lexical",lexical_scores),
                             ("structure",structure_scores)] if key in mapping]}
            # Package cost can only increase. Prune individually infeasible
            # candidates before repeated MMR ranking, while retaining shorter
            # candidates that may still fit. The tokenizer path is exact.
            item_cache={key:make_item(key) for key in scores}
            for key in list(scores):
                if token_cost(package+[item_cache[key]],tokenizer)>token_budget:scores.pop(key)
            if not scores:break
            def rank(key):
                score=scores[key][0]
                if enable_mmr and selected:
                    vector=index.vectors.get(key) or self._vector(self._materialize(records[key],state).content)
                    similar=max(cosine(vector,index.vectors.get(other) or self._vector(self._materialize(records[other],state).content))
                                for other in selected)
                    same_source=any(records[key].sources==records[other].sources for other in selected)
                    return mmr_lambda*score-(1-mmr_lambda)*max(0,similar)-(0.02 if same_source else 0)
                return score
            key=max(scores,key=lambda k:(rank(k),k))
            scores.pop(key)
            item=item_cache[key]
            proposed=package+[item]
            cost=token_cost(proposed,tokenizer)
            if cost<=token_budget:
                selected.append(key);package=proposed;used=cost
        if not package:used=token_cost([],tokenizer) if token_budget>=token_cost([],tokenizer) else 0
        if record_access and selected:
            with self._mutex:
                changes=[];events=[]
                for key in selected:
                    current=self._state.memories.get(key)
                    # Access accounting does not reintroduce a concurrently removed entry.
                    if current is None:continue
                    changes.append(replace(current,access_count=current.access_count+1,last_access_at=now,
                                           access_history=(*current.access_history,now)[-2:]))
                    events.append(self._event(current,"accessed",now,read_snapshot=state.seq))
                if changes:self._commit(changes,events,index_changed=False)
        return {"snapshot_seq":state.seq,"memories":package,"used_tokens":used,"token_budget":token_budget,
                "budget_method":"model_tokenizer" if tokenizer else "conservative_utf8_bytes_not_model_tokens",
                "tokenizer":getattr(tokenizer,"name",type(tokenizer).__name__) if tokenizer else None,
                "embedding_backend":self.embedder.name,"ann":diagnostics,"lexical":lexical_diagnostics,
                "latency_ms":(time.perf_counter()-started)*1000,"candidate_count":len(candidates),
                "index_version":state.index_version,"temporal":temporal_diagnostics,
                **({"ranking":ranking_diagnostics} if ranking_diagnostics is not None else {})}

    def _archive_load(self,memory):
        if not memory.archive_ref:raise StorageCorruption("Archive record lacks archive_ref")
        path=self.path/"archive"/memory.archive_ref
        try:data=checked(json.loads(zlib.decompress(path.read_bytes())))
        except Exception as exc:raise StorageCorruption(f"Archive cannot be verified: {memory.id}") from exc
        if data.get("id")!=memory.id:raise StorageCorruption("Archive identity mismatch")
        return data

    def _materialize(self,memory,snapshot=None):
        if memory.status!="archived":return memory
        original=(snapshot.archive_cache[memory.id] if snapshot is not None and memory.id in snapshot.archive_cache
                  else Memory.from_dict(self._archive_load(memory)))
        return replace(original,status=memory.archived_status or original.status,valid_from=memory.valid_from,
                       valid_to=memory.valid_to,event_time=memory.event_time if memory.event_time is not None else original.event_time,
                       updated_at=memory.updated_at,access_count=memory.access_count,
                       access_history=memory.access_history,last_access_at=memory.last_access_at)

    def _archive(self,memory,reason,now):
        filename=f"{memory.id}-{uuid.uuid4().hex[:8]}.json.zlib"
        data=zlib.compress(canonical(envelope(asdict(memory))),level=9)
        target=self.path/"archive"/filename
        with open(target,"wb") as f:f.write(data);f.flush();os.fsync(f.fileno())
        archived=replace(memory,content="",object="",embedding=(),status="archived",archive_ref=filename,
                         archived_status=memory.status,updated_at=now)
        return archived,self._event(memory,"archived",now,reason=reason)

    def maintain(self,user_id,session_id,*,max_active=200,half_life_days=30,idle_days=30,
                 enable_time=True,enable_capacity=True,enable_conflict=True,now=None,
                 lru_k=2,consolidate=False,summary_min=3,topic=None,shared=False,summary_max_chars=400,
                 summary_trigger_tokens=None):
        if max_active<0:raise ValueError("max_active must be non-negative")
        if lru_k not in {1,2}:raise ValueError("This prototype retains two accesses; lru_k must be 1 or 2")
        if consolidate and (summary_min<1 or summary_max_chars<1 or
                            (summary_trigger_tokens is not None and summary_trigger_tokens<1)):
            raise ValueError("Summary thresholds and budgets must be positive")
        now=stamp(now,default=self.clock())
        with self._mutex:
            partition=[m for m in self._state.memories.values()
                       if self._same_partition(m,user_id,session_id,shared)]
            changes=[];events=[];targets={};summaries=[];summary_checks=[]
            if enable_conflict:
                for m in partition:
                    if (m.status=="superseded" and not m.protected and
                            m.valid_to is not None and m.valid_to<=now):
                        targets[m.id]=(m,"conflict_superseded")
            if enable_time:
                for m in partition:
                    if (m.status=="active" and not m.protected and not m.permanent and
                        now-m.updated_at>half_life_days*86400 and now-m.last_access_at>idle_days*86400):
                        targets[m.id]=(m,"time_decay_idle")
            if consolidate:
                groups=defaultdict(list)
                for m in partition:
                    if (m.kind=="episode" and m.status=="active" and not m.protected
                        and m.valid_from<=now and (m.valid_to is None or now<m.valid_to)
                        and (m.event_time is None or m.event_time<=now) and (topic is None or m.topic==topic)):
                        groups[(m.topic or "一般经历",m.valid_to,m.condition,m.negated)].append(m)
                for (group,until,condition,negated),items in groups.items():
                    source_cost=sum(token_cost(m.content,self.default_tokenizer) for m in items)
                    if len(items)<2 or (len(items)<summary_min and
                        (summary_trigger_tokens is None or source_cost<summary_trigger_tokens)):
                        continue
                    items.sort(key=lambda m:(m.event_time if m.event_time is not None else m.created_at,m.id))
                    texts=[m.content if m.event_time is None else f"事件时间 {iso(m.event_time)}：{m.content}" for m in items]
                    proposed=self.summarizer([m.public() for m in items]) if self.summarizer else None
                    if self.summarizer and not isinstance(proposed,str):
                        raise ValueError("Expected summary text")
                    summary_text,reason=supported_summary(texts,summary_max_chars,proposed)
                    summary_checks.append({"topic":group,"source_ids":[m.id for m in items],"source_cost":source_cost,
                                           "status":reason or "accepted"})
                    if reason:
                        continue
                    visible_from=max(max(m.valid_from,m.event_time if m.event_time is not None else m.valid_from)
                                     for m in items)
                    summary=Memory(id=uuid.uuid4().hex,user_id=user_id,session_id=session_id,shared=shared,
                        kind="summary",subject=user_id,predicate="主题摘要",object=group,content=summary_text,
                        valid_from=visible_from,valid_to=until,condition=condition,negated=negated,
                        created_at=now,updated_at=now,
                        last_access_at=now,importance=max(m.importance for m in items),topic=group,
                        sources=tuple(dict.fromkeys(s for m in items for s in m.sources)),
                        summary_of=tuple(m.id for m in items))
                    summary=replace(summary,embedding=self._vector(summary_text),embedding_backend=self.embedder.name)
                    summaries.append((summary,summary_checks[-1]))
                    for m in items:targets[m.id]=(m,"consolidated")
            active=[m for m in partition if m.status=="active" and m.id not in targets]
            active.extend(summary for summary,_ in summaries)
            if enable_capacity:
                # Cold entries have fewer than K accesses; otherwise use the
                # Kth-last access rather than a single accidental recent hit.
                def utility(m):
                    kth=m.access_history[-lru_k] if len(m.access_history)>=lru_k else 0
                    return (m.importance, len(m.access_history)>=lru_k,kth,math.log1p(m.access_count),m.created_at)
                removable=sorted((m for m in active if not m.protected),key=utility)
                excess=max(0,len(active)-max_active)
                for m in removable[:excess]:targets[m.id]=(m,"capacity_lru_k")
            retained_summaries=[]
            for summary,check in summaries:
                if targets.pop(summary.id,None) is not None:
                    check["status"]="capacity"
                    for source_id in summary.summary_of:
                        source,_=targets[source_id]
                        targets[source_id]=(source,"capacity_lru_k")
                else:
                    retained_summaries.append(summary)
                    events.append(self._event(summary,"consolidated",now))
            for memory,reason in targets.values():
                archived,event=self._archive(memory,reason,now)
                changes.append(archived);events.append(event)
            changes.extend(retained_summaries)
            seq=self._commit(changes,events) if changes else self._state.seq
            remaining=sum(1 for m in self._state.memories.values() if self._same_partition(m,user_id,session_id,shared) and m.status=="active")
            return {"seq":seq,"archived":len(targets),"archived_ids":list(targets),
                    "summaries":[m.id for m in retained_summaries],"active_remaining":remaining,
                    "unsatisfied_budget":max(0,remaining-max_active),"protected_not_evicted":True,
                    "summary_method":"validated_excerpts" if self.summarizer else "episode_excerpt_deduplication",
                    "summary_cost_unit":"tokens" if self.default_tokenizer else "utf8_bytes",
                    "summary_checks":summary_checks}

    def restore(self,memory_id,user_id,session_id,*,now=None):
        with self._mutex:
            memory=self._state.memories.get(memory_id)
            if memory is None or not self._accessible(memory,user_id,session_id):raise KeyError("Memory not found")
            if memory.status!="archived":raise ValueError("Memory is not archived")
            original=self._materialize(memory)
            now=stamp(now,default=self.clock())
            # Restoring storage must not create a competing current truth or
            # bypass version rules that have evolved since the archive.
            if original.status=="active":
                for current in self._state.memories.values():
                    if (current.id==memory_id or current.status!="active" or
                        not self._same_partition(current,original.user_id,original.session_id,original.shared)):
                        continue
                    if (current.subject==original.subject and current.predicate==original.predicate and
                        current.condition==original.condition and current.kind==original.kind and
                        self._overlap(current,original) and current.object!=original.object and
                        not (current.multi_valued or original.multi_valued)):
                        if current.valid_from>=original.valid_from:
                            original=replace(original,status="superseded",valid_to=current.valid_from)
                        else:original=replace(original,status="pending")
            restored=replace(original,status=original.status,archive_ref=None,updated_at=now)
            seq=self._commit([restored],[self._event(memory,"restored",now)])
            # Retain file until checkpoint for old in-flight snapshot readers.
            return {"seq":seq,"memory":restored.public(),"id":memory_id}

    def delete(self,memory_id,user_id,session_id):
        with self._mutex:
            self._drain_checkpoint()
            self._assert_open()
            memory=self._state.memories.get(memory_id)
            if memory is None or not self._accessible(memory,user_id,session_id):raise KeyError("Memory not found")
            # Remove summaries derived from this source as well.
            ids={memory_id}
            ids.update(m.id for m in self._state.memories.values() if memory_id in m.summary_of)
            self._checkpoint_waiters+=1
            try:
                seq=self._commit([], [self._event(memory,"deleted",self.clock())],list(ids))
                self._save_current()
            finally:
                self._checkpoint_waiters-=1
            referenced={m.archive_ref for m in self._state.memories.values() if m.archive_ref}
            for path in (self.path/"archive").glob("*.json.zlib"):
                if path.name not in referenced:path.unlink()
            # Clear cached content representations and recent working memory.
            self._vector_cache.clear();self._working.clear()
            with self._index_mutex:
                self._index_cache.clear();self._lexical_cache.clear();self._temporal_cache.clear()
            return {"seq":seq,"deleted_ids":sorted(ids)}

    @staticmethod
    def _timeline(state,user_id,session_id,memory_id=None):
        return [dict(e) for e in state.events if e["user_id"]==user_id and
                (e.get("shared") or e["session_id"]==session_id) and
                (memory_id is None or e["memory_id"]==memory_id)]

    def timeline(self,user_id,session_id,memory_id=None):
        return self._timeline(self._state,user_id,session_id,memory_id)

    def session_view(self,user_id,session_id):
        """Render records and events from a single committed state."""
        state=self._state
        rows=[]
        for m in state.memories.values():
            if self._accessible(m,user_id,session_id):
                row=m.public()
                row.pop("embedding")
                row.pop("archive_ref")
                rows.append(row)
        return dict(seq=state.seq,memories=rows,events=self._timeline(state,user_id,session_id))

    def list_memories(self,user_id,session_id,*,include_archived=True):
        state=self._state
        return [m.public() for m in state.memories.values() if self._accessible(m,user_id,session_id)
                and (include_archived or m.status!="archived")]

    def stats(self):
        with self._mutex:
            state=self._state
            checkpoint={"background":self.background_checkpoint,"target":self._checkpoint_target,
                        "published":self._last_checkpoint,"failed":self._checkpoint_error is not None}
            size=lambda paths:sum(p.stat().st_size for p in paths if p.exists())
            categories={"segments":size((self.path/"segments").glob("*.jsonl")),
                        "wal":size([self.path/"wal.jsonl"]),"checkpoint":size([self.path/"checkpoint.json"]),
                        "archive":size((self.path/"archive").glob("*.json.zlib"))}
        categories["total"]=sum(categories.values())
        active=[m for m in state.memories.values() if m.status=="active"]
        return {"seq":state.seq,"index_version":state.index_version,"count":len(state.memories),"failed":self._failed,
                "checkpoint":checkpoint,
                "active":len(active),"statuses":dict(Counter(m.status for m in state.memories.values())),
                "bytes_by_type":categories,"active_content_bytes":sum(len(m.content.encode("utf-8")) for m in active),
                "index_ids":sorted(m.id for m in state.memories.values() if m.status in {"active","superseded"}),
                "embedding_backend":self.embedder.name,"recovery_seconds":self.recovery_seconds,
                "working_memory_sessions":len(self._working),"timeline_events":len(state.events)}
