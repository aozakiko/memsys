"""Verify the course walkthrough against actual HTTP requests and durable events."""
import json
from threading import Thread
from urllib.request import Request, urlopen

from memory_system import MemoryStore
from memory_system.web import make_server


def test_replay_is_independent_and_recovery_preserves_versions(tmp_path):
    with MemoryStore(tmp_path) as store, make_server(store, 0) as server:
        store.write("campus-student", "database-lab", "原有工作台记录")
        before = store.session_view("campus-student", "database-lab")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            request = Request(base+"/api/replay", data=b"{}", headers={"Content-Type":"application/json"})
            with urlopen(request, timeout=15) as response:
                demo = json.load(response)
        finally:
            server.shutdown()
            thread.join()
        assert before == store.session_view("campus-student", "database-lab")
    write, access, update, history, archive, restored = demo["frames"]
    original = write["current"]["fact"]
    replacement = update["current"]["fact"]
    assert original["object"] == "2027-03-08" and replacement["object"] == "2027-03-12"
    assert access["action"]["snapshot"] == write["current"]["snapshot"]
    assert access["versions"][0]["access_count"] == 1
    assert update["versions"][1]["replaces"] == [original["id"]]
    assert update["versions"][0]["valid_to"] == replacement["valid_from"]
    assert history["action"]["fact"]["id"] == original["id"]
    assert archive["history"]["fact"] is None
    assert archive["expanded"]["fact"]["id"] == original["id"]
    assert archive["action"]["archived_ids"] == [original["id"]]
    assert restored["current"]["fact"]["id"] == replacement["id"]
    assert restored["history"]["fact"]["id"] == original["id"]
    assert restored["versions"][0]["status"] == "superseded"
    assert restored["current"]["snapshot"] == demo["verified_seq"]
    assert [e["event"] for e in restored["events"] if e["memory_id"] == original["id"]] == [
        "inserted", "accessed", "superseded", "accessed", "archived", "restored"]


def test_view_and_timeline_expose_only_visible_events(tmp_path):
    with MemoryStore(tmp_path) as store:
        private = store.write("u", "a", "私有")["id"]
        shared = store.write("u", "a", "共享", shared=True)["id"]
        store.write("v", "b", "另一个用户", shared=True)
        view = store.session_view("u", "b")
        assert [m["id"] for m in view["memories"]] == [shared]
        assert "embedding" not in view["memories"][0]
        assert [e["memory_id"] for e in view["events"]] == [shared]
        assert store.timeline("u", "b", private) == []
        assert store.timeline("u", "a", shared) == view["events"]
