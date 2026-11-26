"""Small local-only HTTP demonstration. Not an authenticated multi-tenant server."""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs,urlparse

from .store import MemoryStore


def serve(data_path,port=8765,qa=None,**options):
    store=MemoryStore(data_path,**options)
    page=(Path(__file__).parent/"static"/"index.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def _json(self,value,status=200):
            raw=json.dumps(value,ensure_ascii=False).encode("utf-8")
            self.send_response(status);self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(raw)));self.send_header("Cache-Control","no-store")
            self.end_headers();self.wfile.write(raw)
        def _guard(self):
            host=self.headers.get("Host","").split(":")[0]
            origin=self.headers.get("Origin")
            if host not in {"127.0.0.1","localhost"}:raise ValueError("Local host required")
            if origin and origin not in {f"http://127.0.0.1:{port}",f"http://localhost:{port}"}:
                raise ValueError("Cross-origin requests are not allowed")
        def do_GET(self):
            try:
                self._guard()
                url=urlparse(self.path)
                if url.path=="/":
                    self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8")
                    self.send_header("Content-Length",str(len(page)));self.end_headers();self.wfile.write(page);return
                params=parse_qs(url.query);user=params.get("user",["demo-student"])[0]
                session=params.get("session",["study-01"])[0]
                if url.path=="/api/stats":self._json(store.stats())
                elif url.path=="/api/memories":self._json(store.list_memories(user,session))
                elif url.path=="/api/timeline":self._json(store.timeline(user,session))
                else:self._json({"error":"Not found"},404)
            except Exception as exc:self._json({"error":str(exc)},400)
        def do_POST(self):
            try:
                self._guard()
                if self.headers.get_content_type()!="application/json":raise ValueError("JSON requests required")
                length=int(self.headers.get("Content-Length","0"))
                if not (0<length<=1_100_000):raise ValueError("Invalid request length")
                data=json.loads(self.rfile.read(length));user=data.pop("user_id","demo-student")
                session=data.pop("session_id","study-01")
                if self.path=="/api/write":result=store.ingest(user,session,**data)
                elif self.path=="/api/query":result=store.query(user,session,**data)
                elif self.path=="/api/answer":
                    if qa is None:raise ValueError("Local generator is not configured; start with --generator-path")
                    question=data.pop('text')
                    if 'token_budget' in data:data['memory_budget']=data.pop('token_budget')
                    result=qa.answer(store,user,session,question,**data)
                elif self.path=="/api/maintain":result=store.maintain(user,session,**data)
                elif self.path=="/api/restore":result=store.restore(data["memory_id"],user,session)
                elif self.path=="/api/delete":result=store.delete(data["memory_id"],user,session)
                elif self.path=="/api/demo":
                    from .cli import seed_demo
                    result=seed_demo(store,user,session)
                else:self._json({"error":"Not found"},404);return
                self._json(result)
            except Exception as exc:self._json({"error":str(exc)},400)
    server=ThreadingHTTPServer(("127.0.0.1",int(port)),Handler)
    print(f"Local demonstration: http://127.0.0.1:{port}",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();store.close()
