"""Optional browser regression test, with a transparent fixture by default."""

import os, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from hexaprism import Session
from hexaprism.lab import server


def main():
    live = len(sys.argv) > 1
    session = Session(sys.argv[1], sys.argv[2], sys.argv[3]) if live else Session("fixture")
    if not live:
        session.scorer = lambda q, x: "ABCD"[x.index("Rome")]
    srv = server(session)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, executable_path=os.getenv("CHROMIUM_PATH"))
            page = browser.new_page(viewport={"width": 1280, "height": 920})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(srv.origin)
            page.click("#run")
            expect(page.locator("#run")).to_be_enabled(timeout=90000)
            print(page.locator("#headline").inner_text())
            assert page.locator("#votes span").count() >= 3
            if os.getenv("HP_SCREEN"):
                page.screenshot(path=os.getenv("HP_SCREEN"), full_page=True)
            page.click("#field")
            page.click("#run")
            expect(page.locator("#headline")).to_have_text("BK-4817")
            page.fill("#anchor", "unknown")
            page.click("#run")
            expect(page.locator("#headline")).to_have_text("Review needed")
            page.set_viewport_size({"width": 360, "height": 780})
            for name in ["choice", "field"]:
                page.click("#" + name)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            if not live:
                page.click("#choice")
                for s in ["single", "balanced", "probability", "adaptive", "bounded"]:
                    page.select_option("#strategy", s)
                    page.click("#run")
                    expect(page.locator("#headline")).to_have_text("B · Rome")
            assert not errors, errors
            browser.close()
    finally:
        srv.shutdown()
        srv.server_close()
        session.close()


if __name__ == "__main__":
    main()
