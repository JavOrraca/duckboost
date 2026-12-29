"""Follow the Agents page to the plugin and check the rendered layouts."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import shutil
import sys

from playwright.sync_api import sync_playwright


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def check_prompts(page, width, count):
    page.evaluate("document.fonts.ready")
    blocks = page.locator(".code-copy-outer-scaffold:has(pre.agent-prompt)")
    assert blocks.count() == count, (page.url, width)
    for block in blocks.all():
        prompt = block.locator("pre.agent-prompt")
        # A hard newline in the source can strand a word when the browser also wraps it.
        text = prompt.text_content().strip()
        assert "\n" not in text, (page.url, width, "hard break")
        assert prompt.evaluate("el => el.scrollWidth <= el.clientWidth + 1"), (page.url, width)
        if width == 390:
            block.locator(".code-copy-button").tap()
            assert page.evaluate("navigator.clipboard.readText()") == text, page.url


def check(page, width):
    check_prompts(page, width, 1)
    names = page.locator('#skills a[href$="/SKILL.md"]')
    assert names.count() == 6
    for link in names.all():
        # A range measures the text lines even if the link is an inline block.
        lines = link.evaluate("""el => {
            const text = document.createRange();
            text.selectNodeContents(el);
            return new Set([...text.getClientRects()].map(r => Math.round(r.top))).size;
        }""")
        assert lines == 1, (width, link.inner_text(), lines)
    if width <= 430:
        assert page.locator("#skills dt").count() == 6
        assert page.locator("#skills dt").evaluate_all("""terms => terms.every(term =>
            term.nextElementSibling.getBoundingClientRect().top >= term.getBoundingClientRect().bottom - 1
        )"""), f"Prompts must sit below skill names at {width}px"
    tabs = page.get_by_role("tab")
    assert tabs.count() == 4
    for tab in tabs.all():
        tab.click()
        assert tab.get_attribute("aria-selected") == "true"
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        overflow = page.locator(".skill-downloads a, .nav-tabs, .navbar-nav, #skills dd").evaluate_all(
            "els => els.filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.innerText)"
        )
        assert not overflow, (width, overflow)
    tabs.first.click()


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "_site"
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    handler = partial(QuietHandler, directory=root)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=chrome)
        base = f"http://127.0.0.1:{server.server_port}"
        for width in (1440, 1024, 768, 430, 390, 375, 320):
            page = browser.new_page(viewport={"width": width, "height": 844},
                                    is_mobile=width <= 430, has_touch=width <= 430)
            if width == 390:
                page.context.grant_permissions(["clipboard-read", "clipboard-write"], origin=base)
            page.goto(f"{base}/vignettes/tuning.html")
            check_prompts(page, width, 1)
            page.goto(f"{base}/agents.html")
            check_prompts(page, width, 2)
            first_prompt = page.locator("pre.agent-prompt").first.text_content()
            assert "https://javorraca.github.io/duckboost/AGENTS.md" in first_prompt
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            example = page.locator("#go-further-with-the-plugin")
            assert example.locator('a[href="https://github.com/JavOrraca/duckboost-plugin"]').is_visible()
            example.locator('a[href$="plugin.html#install"]').click()
            page.wait_for_url("**/plugin.html#install")
            page.wait_for_selector("#install")
            check(page, width)
            page.locator(".quarto-color-scheme-toggle").first.click()
            page.wait_for_selector("body.quarto-dark")
            check(page, width)
            print(f"Agents links, plugin labels, prompts, tabs and navigation passed at {width}px.")
            page.close()
        browser.close()
        server.shutdown()


if __name__ == "__main__":
    main()
