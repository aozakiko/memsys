import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright, expect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_system.course import StudyExtractor
from memory_system.store import MemoryStore
from memory_system.web import make_server


def inspect(page, base, output):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("response", lambda response: errors.append(response.url) if response.status >= 400 else None)
    page.set_default_timeout(6500)
    page.goto(base)
    sel = page.locator
    expect(sel("#loaded")).to_be_visible()
    snapshots = []

    def snap(name):
        if page.evaluate("document.documentElement.scrollWidth>window.innerWidth"):
            raise AssertionError("Page exceeds viewport: "+name)
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=output / (name+".png"), full_page=True)

    for i, count in enumerate([1,2,4,5,6,7]):
        if i:
            page.click("#next")
        expect(sel("#events .event")).to_have_count(count)
        expect(sel("#answers strong").first).to_have_text("03 月 08 日" if i < 2 else "03 月 12 日")
        if i >= 2:
            expect(sel("#answers strong").last).to_have_text("未命中" if i == 4 else "03 月 08 日")
        snapshots.append(dict(step=sel("#stage").inner_text(), events=count, results=sel("#answers").inner_text()))
        snap(f"step-{i+1}")
        if i == 4:
            page.check("#archiveRead")
            expect(sel("#answers strong").last).to_have_text("03 月 08 日")
            snap("archive-read")
    expect(sel("#note")).to_contain_text("重启核验通过")
    page.click("#filters button:nth-child(2)")
    expect(sel("#events .event")).to_have_count(6)
    page.click("#filters button:nth-child(3)")
    expect(sel("#events .event")).to_have_count(1)
    page.click("#filters button:first-child")
    page.click("#evidence summary")
    expect(sel("#evidenceBody")).to_contain_text("2027-03-12")
    snap("sources")
    page.set_viewport_size({"width":1366,"height":768})
    page.click("#evidence summary")
    page.click("#steps button:nth-child(5)")
    expect(sel("#archiveOption")).to_be_in_viewport()
    snap("projector")
    page.set_viewport_size({"width":375,"height":812})
    page.click("#steps button:nth-child(3)")
    snap("mobile")
    page.click("#again")
    expect(sel("#events .event")).to_have_count(1)
    page.click("#labTab")
    expect(sel("#count")).to_contain_text("0 条")
    page.fill("#writeText","我现在住在武汉。")
    page.click("#write button")
    expect(sel("#records")).to_contain_text("武汉")
    page.fill("#session","second")
    expect(sel("#write button")).to_be_disabled()
    page.click("#scope button[type=submit]")
    expect(sel("#count")).to_contain_text("0 条")
    expect(sel("#timeline .event")).to_have_count(0)
    page.fill("#session","study-01")
    page.click("#scope button[type=submit]")
    expect(sel("#count")).to_contain_text("1 条")
    page.fill("#queryText","我住在哪座城市？")
    page.click("#query .primary")
    expect(sel("#timeline .event")).to_have_count(2)
    page.fill("#writeText","我现在住在上海。")
    page.click("#write button")
    expect(sel("#records")).to_contain_text("已被取代")
    snap("mobile-lab")
    page.click("#conflicts")
    expect(sel("#records .archived")).to_have_count(1)
    page.click("[data-restore]")
    expect(sel("#records")).to_contain_text("已被取代")
    expect(sel("#timeline .event")).to_have_count(5)
    page.click("#all")
    expect(sel("#timeline .event")).to_have_count(6)
    page.set_viewport_size({"width":1366,"height":900})
    snap("lab")
    page.reload()
    page.click("#labTab")
    expect(sel("#count")).to_contain_text("2 条")
    page.click("#records .record:last-child [data-trace]")
    expect(sel("#timeline .event")).to_have_count(5)
    if errors:
        raise AssertionError(errors)
    return snapshots


def main(output, channel):
    output.mkdir(parents=True, exist_ok=True)
    with (TemporaryDirectory() as tmp, MemoryStore(tmp, extractor=StudyExtractor()) as store,
          make_server(store, 0) as server, sync_playwright() as p):
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            browser = p.chromium.launch(channel=channel, headless=True)
            page = browser.new_page(viewport={"width":1366, "height":900})
            results = inspect(page, f"http://127.0.0.1:{server.server_port}", output)
            report = dict(browser=browser.version, steps=results, events=len(store.timeline("demo-student","study-01")),
                          isolated=len(store.timeline("demo-student","second")))
            (output/"browser.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
            print(report)
            browser.close()
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the local lifecycle walkthrough in a headless browser.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    main(args.output, args.channel)
