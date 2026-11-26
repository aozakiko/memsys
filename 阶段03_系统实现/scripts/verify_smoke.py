"""Actual CLI/HTTP smoke run in temporary storage; no persistent service left."""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def http(url,payload=None):
    body=None if payload is None else json.dumps(payload).encode("utf-8")
    request=urllib.request.Request(url,body,{"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=10) as response:
        raw=response.read()
        return json.loads(raw) if response.headers.get_content_type()=="application/json" else raw.decode("utf-8")


def main():
    sys.path.insert(0,str(ROOT))
    from memory_system import MemoryStore
    results={"at":datetime.now(timezone.utc).isoformat(),"python":sys.version,"checks":[]}
    with tempfile.TemporaryDirectory(prefix="memory_smoke_") as temp:
        base=[sys.executable,"-X","utf8","-m","memory_system","--data",str(Path(temp)/"cli")]
        demo=subprocess.run(base+["demo"],cwd=ROOT,capture_output=True,check=True)
        data=json.loads(demo.stdout)
        assert len(data["written"])==5
        assert data["historical_query"]["memories"]
        results["checks"].append({"name":"cli_demo","passed":True,"writes":5})
        stats=json.loads(subprocess.run(base+["stats"],cwd=ROOT,capture_output=True,check=True).stdout)
        assert stats["count"]==5
        results["checks"].append({"name":"cli_restart_stats","passed":True,"count":stats["count"]})
        sock=socket.socket();sock.bind(("127.0.0.1",0));port=sock.getsockname()[1];sock.close()
        path=Path(temp)/"web"
        process=subprocess.Popen([sys.executable,"-X","utf8","-m","memory_system","--data",str(path),
                                  "serve","--port",str(port)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            deadline=time.monotonic()+20
            while True:
                try:page=http(f"http://127.0.0.1:{port}/");break
                except Exception:
                    if time.monotonic()>deadline:raise
                    time.sleep(.1)
            assert "长期记忆" in page
            result=http(f"http://127.0.0.1:{port}/api/write",{"user_id":"smoke","session_id":"one","text":"我现在住在武汉"})
            key=result["results"][0]["id"]
            package=http(f"http://127.0.0.1:{port}/api/query",{"user_id":"smoke","session_id":"one","text":"居住城市 武汉","token_budget":8000})
            assert key in {m["id"] for m in package["memories"]}
            timeline=http(f"http://127.0.0.1:{port}/api/timeline?user=smoke&session=one")
            assert any(e["event"]=="accessed" for e in timeline)
            results["checks"].append({"name":"http_page_write_query_timeline","passed":True})
        finally:
            # Abrupt termination is intentional here; next open tests durability.
            process.terminate();process.communicate(timeout=10)
        with MemoryStore(path) as store:
            assert key in store.snapshot().memories
            results["checks"].append({"name":"http_termination_restart","passed":True,"count":store.stats()["count"]})
    out=ROOT/"验证结果";out.mkdir(exist_ok=True)
    (out/"CLI_Web烟测.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    hashes={str(p.relative_to(ROOT)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/"memory_system").rglob("*")) if p.suffix in {".py",".html"}}
    (out/"核心源码SHA256.json").write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
