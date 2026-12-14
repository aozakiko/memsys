"""Package one verified timeline as a self-contained, read-only HTML file."""
import argparse
import json
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from memory_system.replay import capture


def export(path):
    static = APP / "memory_system/static"
    html = (static / "index.html").read_text(encoding="utf8")
    css = (static / "app.css").read_text(encoding="utf8")
    js = (static / "app.js").read_text(encoding="utf8")
    data = json.dumps(capture(), ensure_ascii=False).replace("<", r"\u003c")
    html = html.replace('<link rel="stylesheet" href="/app.css">', f"<style>{css}</style>")
    html = html.replace('<script defer src="/app.js"></script>', "")
    html = html.replace("</body>", f'<script id="savedReplay" type="application/json">{data}</script>'
                                  f"<script>{js}</script></body>")
    with path.open("x", encoding="utf8") as handle:
        handle.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
