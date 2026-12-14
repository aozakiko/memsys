from __future__ import annotations
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from memory_system import MemoryStore,StorageCorruption,WriterLocked
from memory_system.extraction import RuleExtractor


def at(day):return datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()


def put(store,obj="武汉",**kw):
    return store.write("u","s",f"城市是{obj}",subject="u",predicate="city",object=obj,
                       valid_from=kw.pop("valid_from","2026-01-01"),**kw)


def query(store,text="city",**kw):
    return store.query("u","s",text,token_budget=8000,record_access=False,**kw)


def test_durable_restart_and_compaction(tmp_path):
    with MemoryStore(tmp_path,checkpoint_every=2,segment_bytes=200) as store:
        key=put(store)["id"]
        store.query("u","s","武汉",token_budget=8000)
        assert store.stats()["seq"]==2
        assert store.stats()["bytes_by_type"]["checkpoint"]>0
    with MemoryStore(tmp_path) as store:
        assert store.snapshot().memories[key].access_count==1
        assert key in store.stats()["index_ids"]


def test_cross_process_writer_lock(tmp_path):
    with MemoryStore(tmp_path) as store:
        code="from memory_system import MemoryStore;MemoryStore(r'%s')"%str(tmp_path)
        result=subprocess.run([sys.executable,"-X","utf8","-c",code],capture_output=True)
        assert result.returncode!=0 and b"WriterLocked" in result.stderr


def test_duplicate_updates_access_and_timeline(tmp_path):
    with MemoryStore(tmp_path) as store:
        a=put(store);b=put(store)
        assert a["id"]==b["id"] and b["action"]=="duplicate"
        assert len(store.snapshot().memories)==1
        assert b["memory"]["access_count"]==1
        assert store.timeline("u","s")[-1]["event"]=="confirmed_duplicate"


def test_explicit_update_and_historical_query(tmp_path):
    with MemoryStore(tmp_path) as store:
        old=put(store)
        new=put(store,"上海",valid_from="2026-07-01",correction=True)
        assert new["action"]=="updated"
        assert store.snapshot().memories[old["id"]].status=="superseded"
        past=query(store,as_of="2026-05-01",entity="u")
        present=query(store,as_of="2026-08-01",entity="u")
        assert [m["object"] for m in past["memories"]]==["武汉"]
        assert [m["object"] for m in present["memories"]]==["上海"]


def test_disjoint_periods_and_conditions_coexist(tmp_path):
    with MemoryStore(tmp_path) as store:
        put(store,valid_to="2026-06-01")
        later=put(store,"上海",valid_from="2026-06-01")
        conditional=put(store,"北京",condition="holiday")
        assert later["action"]==conditional["action"]=="inserted"
        assert store.stats()["statuses"]=={"active":3}


def test_ambiguous_conflict_not_injected(tmp_path):
    with MemoryStore(tmp_path) as store:
        put(store)
        conflicting=put(store,"上海")
        assert conflicting["action"]=="pending_conflict"
        assert conflicting["id"] not in {m["id"] for m in query(store,entity="u")["memories"]}


def test_isolation_and_explicit_same_user_sharing(tmp_path):
    with MemoryStore(tmp_path) as store:
        private=put(store)
        shared=store.write(
            "u","s","共享课程",subject="course",predicate="name",object="数据库",shared=True,
            valid_from="2026-01-01")
        store.write("other","s","秘密",subject="u",predicate="city",object="泄漏",valid_from="2026-01-01")
        out=store.query("u","different","课程 城市",entity="u",token_budget=10000,record_access=False)
        ids={m["id"] for m in out["memories"]}
        assert private["id"] not in ids and shared["id"] in ids
        assert all(m["object"]!="泄漏" for m in out["memories"])


def test_entity_graph_two_hops(tmp_path):
    with MemoryStore(tmp_path) as store:
        a=store.write("u","s","数据库由刘老师任教",subject="数据库",predicate="教师",object="刘老师",valid_from="2026-01-01")
        b=store.write("u","s","刘老师办公室A302",subject="刘老师",predicate="办公室",object="A302",valid_from="2026-01-01")
        one=query(store,"课程",entity="数据库",hops=1,enable_semantic=False,enable_lexical=False)
        two=query(store,"课程",entity="数据库",hops=2,enable_semantic=False,enable_lexical=False)
        assert {m["id"] for m in one["memories"]}=={a["id"]}
        assert {m["id"] for m in two["memories"]}=={a["id"],b["id"]}


def test_budget_applies_to_whole_package(tmp_path):
    with MemoryStore(tmp_path) as store:
        put(store)
        empty=store.query("u","s","武汉",token_budget=1,record_access=False)
        assert empty["memories"]==[] and empty["used_tokens"]<=1
        result=query(store,"武汉")
        assert len(json.dumps(result["memories"],ensure_ascii=False,sort_keys=True).encode("utf-8"))<=result["token_budget"]


def test_protected_capacity_reports_unsatisfied_budget(tmp_path):
    with MemoryStore(tmp_path) as store:
        put(store,protected=True)
        out=store.maintain("u","s",max_active=0,enable_time=False)
        assert out["archived"]==0 and out["unsatisfied_budget"]==1


def test_permanent_no_time_decay_but_ordinary_archive_restore(tmp_path):
    with MemoryStore(tmp_path,clock=lambda:at("2026-11-26")) as store:
        protected=put(store,permanent=True,now="2026-01-01")
        event=store.write("u","s","跑步完成",kind="episode",subject="u",predicate="活动",object="跑步",
                          valid_from="2026-01-01",now="2026-01-01")
        out=store.maintain("u","s",max_active=9,half_life_days=30,idle_days=30)
        assert event["id"] in out["archived_ids"] and protected["id"] not in out["archived_ids"]
        assert store.snapshot().memories[event["id"]].content==""
        store.restore(event["id"],"u","s")
        assert store.snapshot().memories[event["id"]].content=="跑步完成"


def test_extract_summary_provenance_and_delete(tmp_path):
    with MemoryStore(tmp_path) as store:
        ids=[]
        for i in range(4):
            ids.append(store.write("u","s","完成练习。第3章周四交。",kind="episode",topic="数据库",
                                   deduplicate=False,
                                   valid_from="2026-01-01",object=str(i))["id"])
        out=store.maintain("u","s",consolidate=True,max_active=99,enable_time=False,summary_max_chars=25)
        summary=store.snapshot().memories[out["summaries"][0]]
        assert len(summary.content)<=25 and set(summary.summary_of)==set(ids)
        assert summary.content=="完成练习。第3章周四交。"
        store.delete(ids[0],"u","s")
        assert summary.id not in store.snapshot().memories
        assert ids[0] not in store.snapshot().memories


def test_summary_budget_preserves_originals_and_source_dates(tmp_path):
    with MemoryStore(tmp_path,clock=lambda:at("2026-03-20")) as store:
        first=store.write("u","s","完成复习。考试在4月12日，暂不开放补考。",
                          kind="episode",topic="数据库",valid_from="2026-03-01",event_time="2026-03-02")
        second=store.write("u","s","核对地点。补考申请地点A302。",kind="episode",topic="数据库",
                           valid_from="2026-03-10",event_time="2026-03-11")
        options=dict(consolidate=True,enable_time=False,enable_capacity=False,summary_min=3,summary_trigger_tokens=1)
        rejected=store.maintain("u","s",summary_max_chars=25,**options)
        assert rejected["summary_checks"][0]["status"]=="character_budget"
        assert rejected["seq"]==second["seq"]
        assert all(store.snapshot().memories[mid].status=="active" for mid in (first["id"],second["id"]))
        accepted=store.maintain("u","s",summary_max_chars=300,**options)
        summary=store.snapshot().memories[accepted["summaries"][0]]
        assert summary.valid_from==at("2026-03-11")
        assert "4月12日，暂不开放补考" in summary.content and "A302" in summary.content
        earlier=store.query("u","s","补考",as_of="2026-03-05",include_archived=True,record_access=False)
        assert [m["id"] for m in earlier["memories"]]==[first["id"]]
    with MemoryStore(tmp_path) as store:
        assert store.snapshot().memories[summary.id]==summary
        restored=store.restore(second["id"],"u","s")
        assert restored["memory"]["content"]=="核对地点。补考申请地点A302。"


def test_summary_preserves_conditions_and_checks_proposed_text(tmp_path):
    with MemoryStore(tmp_path,clock=lambda:at("2026-03-20"),
                     summarizer=lambda items: "提前到4月10日。") as store:
        for i in range(3):
            store.write("u","s","复习结束。原定4月12日。",kind="episode",topic="数据库",
                        condition="仅实验班" if i==2 else "普通班",valid_from="2026-03-01",
                        valid_to="2026-04-13",deduplicate=False)
        result=store.maintain("u","s",consolidate=True,summary_min=2,enable_time=False)
        assert [(x["status"],len(x["source_ids"])) for x in result["summary_checks"]]==[("excerpt_coverage",2)]
        assert not result["archived_ids"] and store.stats()["active"]==3
        store.summarizer=None
        result=store.maintain("u","s",consolidate=True,summary_min=2,enable_time=False)
        summary=store.snapshot().memories[result["summaries"][0]]
        assert (summary.condition,summary.valid_to)==("普通班",at("2026-04-13"))


def test_capacity_archives_originals_without_publishing_discarded_summary(tmp_path):
    with MemoryStore(tmp_path,clock=lambda:at("2026-03-20")) as store:
        originals=[
            store.write("u","s",f"练习完成。第{i}章已提交。",kind="episode",topic="数据库",valid_from="2026-03-01")
            for i in range(2)
        ]
        result=store.maintain("u","s",max_active=0,consolidate=True,summary_min=2,enable_time=False)
        assert result["summary_checks"][0]["status"]=="capacity"
        assert result["summaries"]==[] and result["active_remaining"]==0
        assert set(result["archived_ids"])=={record["id"] for record in originals}
        assert all(event["event"]!="consolidated" for event in store.timeline("u","s"))


def test_snapshot_reader_does_not_see_half_update(tmp_path):
    with MemoryStore(tmp_path) as store:
        old=put(store);snap=store.snapshot()
        new=put(store,"上海",valid_from="2026-07-01",correction=True)
        before=query(store,snapshot=snap,entity="u",as_of="2026-08-01")
        after=query(store,entity="u",as_of="2026-08-01")
        assert before["snapshot_seq"]==snap.seq
        assert {m["id"] for m in before["memories"]}=={old["id"]}
        assert {m["id"] for m in after["memories"]}=={new["id"]}
        with pytest.raises(TypeError):snap.memories["x"]=None


@pytest.mark.parametrize("point",["after_wal_fsync","after_segment_fsync","after_publish",
                                  "checkpoint_before_replace","checkpoint_after_replace"])
def test_process_crash_recovery(tmp_path,point):
    initial=MemoryStore(tmp_path,checkpoint_every=0)
    confirmed=put(initial)["id"];initial.close()
    code=("import os;from memory_system import MemoryStore;"
          f"s=MemoryStore({str(tmp_path)!r},checkpoint_every=0);"
          f"os.environ['MEMORY_SYSTEM_CRASH_AT']={point!r};"
          "s.write('u','s','event',kind='episode',valid_from='2026-01-01');s.checkpoint()")
    result=subprocess.run([sys.executable,"-c",code],capture_output=True)
    assert result.returncode==77
    with MemoryStore(tmp_path) as store:
        assert confirmed in store.snapshot().memories
        assert len(store.snapshot().memories)==2
        assert len(store.stats()["index_ids"])==2


def test_torn_tail_can_be_followed_by_new_write(tmp_path):
    store=MemoryStore(tmp_path,checkpoint_every=0);put(store)
    store._lock.close();store._closed=True # Simulate process end without checkpoint.
    with open(tmp_path/"wal.jsonl","ab") as f:f.write(b'{"payload":')
    with MemoryStore(tmp_path,checkpoint_every=0) as store:
        store.write("u","s","next",kind="episode",valid_from="2026-01-01")
    with MemoryStore(tmp_path) as store:assert len(store.snapshot().memories)==2


def test_complete_wal_without_delimiter_can_be_appended(tmp_path):
    store=MemoryStore(tmp_path,checkpoint_every=0);put(store)
    store._lock.close();store._closed=True
    wal=tmp_path/"wal.jsonl";wal.write_bytes(wal.read_bytes().rstrip(b"\n"))
    store=MemoryStore(tmp_path,checkpoint_every=0)
    store.write("u","s","next",kind="episode",valid_from="2026-01-01")
    store._lock.close();store._closed=True
    with MemoryStore(tmp_path) as store:assert len(store.snapshot().memories)==2


def test_expired_equal_fact_is_not_deduped_as_current(tmp_path):
    with MemoryStore(tmp_path,clock=lambda:300) as store:
        a=store.write("u","s","same",subject="u",predicate="p",object="x",valid_from=100,valid_to=200,now=100)
        b=store.write("u","s","same",subject="u",predicate="p",object="x",now=300)
        assert a["id"]!=b["id"] and b["action"]=="inserted"
        assert store.query("u","s","same",as_of=300,token_budget=8000,record_access=False)["memories"]


def test_archived_snapshot_survives_explicit_deletion(tmp_path):
    with MemoryStore(tmp_path) as store:
        memory=put(store)
        store.maintain("u","s",max_active=0,enable_time=False)
        snapshot=store.snapshot()
        store.delete(memory["id"],"u","s")
        old=query(store,"武汉",snapshot=snapshot,include_archived=True,entity="u")
        assert [m["id"] for m in old["memories"]]==[memory["id"]]
        assert not query(store,"武汉",include_archived=True,entity="u")["memories"]


def test_uncertain_segment_failure_poisoned_until_recovery(tmp_path,monkeypatch):
    store=MemoryStore(tmp_path,checkpoint_every=0)
    original=store._append
    def fail_segment(path,value):
        if path.parent.name=="segments":raise OSError("injected segment failure")
        return original(path,value)
    monkeypatch.setattr(store,"_append",fail_segment)
    with pytest.raises(OSError):put(store)
    with pytest.raises(RuntimeError,match="uncertain I/O"):put(store,"上海")
    store.close() # Must not overwrite the durable WAL with an old checkpoint.
    with MemoryStore(tmp_path) as store:
        assert len(store.snapshot().memories)==1
        store.write("u","s","next",kind="episode",valid_from="2026-01-01")
        assert store.stats()["seq"]==2


def test_explicit_archive_vector_only_retrieval(tmp_path):
    with MemoryStore(tmp_path) as store:
        memory=put(store)
        store.maintain("u","s",max_active=0,enable_time=False)
        result=query(store,"武汉",include_archived=True,enable_lexical=False,enable_structure=False)
        assert [m["id"] for m in result["memories"]]==[memory["id"]]


def test_archive_restore_does_not_resurrect_old_current_truth(tmp_path):
    with MemoryStore(tmp_path,clock=lambda:300) as store:
        old=store.write("u","s","city Wuhan",subject="u",predicate="city",object="Wuhan",valid_from=100,now=100)
        store.maintain("u","s",max_active=0,enable_time=False,now=101)
        current=store.write("u","s","now city Shanghai",subject="u",predicate="city",object="Shanghai",valid_from=200,now=200,correction=True)
        assert current["action"]=="updated"
        store.restore(old["id"],"u","s",now=300)
        assert store.snapshot().memories[old["id"]].status=="superseded"
        result=store.query("u","s","city",as_of=300,entity="u",record_access=False,token_budget=8000)
        assert [m["object"] for m in result["memories"]]==["Shanghai"]


def test_multivalue_relation_is_not_replaced_by_now_keyword(tmp_path):
    with MemoryStore(tmp_path) as store:
        a=store.write("u","s","掌握Python",subject="u",predicate="技能",object="Python",valid_from="2026-01-01")
        b=store.write("u","s","现在也掌握Java",subject="u",predicate="技能",object="Java",valid_from="2026-02-01")
        assert b["action"]=="inserted"
        assert store.snapshot().memories[a["id"]].status=="active"


def test_explicit_negation_supersedes_matching_positive(tmp_path):
    with MemoryStore(tmp_path) as store:
        old=store.write("u","s","我住在武汉",subject="u",predicate="居住城市",object="武汉",valid_from="2026-01-01")
        out=store.ingest("u","s","我不再住在武汉",valid_from="2026-02-01")
        assert out["results"][0]["action"]=="updated"
        assert out["results"][0]["memory"]["negated"]
        assert store.snapshot().memories[old["id"]].status=="superseded"


def test_relevance_component_remains_vector_even_for_graph_candidate(tmp_path):
    with MemoryStore(tmp_path) as store:
        store.write("u","s","a different item",subject="course",predicate="teacher",object="person",valid_from="2026-01-01")
        result=query(store,"zzzzzz",entity="course",enable_semantic=False,enable_lexical=False)
        assert result["memories"][0]["score_components"]["relevance"]==0


def test_semantic_dedup_cannot_swallow_explicit_negation(tmp_path):
    with MemoryStore(tmp_path) as store:
        old=store.write("u","s","same evidence",subject="u",predicate="city",object="Wuhan",valid_from=100,now=100)
        new=store.write("u","s","same evidence",subject="u",predicate="city",object="Wuhan",valid_from=100,
                        now=200,negated=True,semantic_dedup=True,correction=True)
        assert new["action"]=="updated" and new["memory"]["negated"]
        assert old["id"]!=new["id"]


def test_lru_k_does_not_accept_unsupported_history_length(tmp_path):
    with MemoryStore(tmp_path) as store:
        with pytest.raises(ValueError,match="lru_k"):
            store.maintain("u","s",lru_k=3)


def test_checksum_corruption_fails_closed(tmp_path):
    with MemoryStore(tmp_path) as store:put(store)
    path=tmp_path/"checkpoint.json";data=json.loads(path.read_bytes())
    data["payload"]["memories"][0]["content"]="tampered"
    path.write_text(json.dumps(data),encoding="utf-8")
    with pytest.raises(StorageCorruption):MemoryStore(tmp_path)


def test_rule_extractor_keeps_actions_outside_model():
    candidate=RuleExtractor().extract("我现在住在武汉","u")[0]
    assert candidate["subject"]=="u" and candidate["object"]=="武汉" and candidate["correction"]
    allergy=RuleExtractor().extract("我对花生过敏","u")[0]
    assert allergy["permanent"]


def test_ablation_switches_and_no_test_time_access_pollution(tmp_path):
    with MemoryStore(tmp_path) as store:
        put(store)
        baseline=store.snapshot().seq
        result=query(store,"武汉",enable_semantic=False,enable_lexical=False,enable_structure=False)
        assert result["memories"]==[]
        assert store.snapshot().seq==baseline
        with pytest.raises(ValueError):query(store,weights=(1,-1,1,1))
