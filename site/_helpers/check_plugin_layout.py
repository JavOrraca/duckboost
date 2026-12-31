"""Check the homepage, copyable tuning SQL, scoring guide and plugin layouts."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import shutil
import sys

from playwright.sync_api import expect, sync_playwright

# Support direct invocation as python site/_helpers/check_plugin_layout.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _helpers.duckrun import parse_json_sets, run_sql
from _helpers.plugin_downloads import ARCHIVE, OUTPUT, VERSION
from _helpers.tuning import SCRIPT, STEPS


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def check_workbench(page):
    snippets = []
    for tab in ("train", "export"):
        page.locator(f"#workbench-{tab}-tab").tap()
        page.locator(".workbench-copy").tap()
        expect(page.locator(".workbench-status")).to_have_text("SQL copied to clipboard.")
        copied = page.evaluate("navigator.clipboard.readText()")
        assert copied == page.locator(f"#workbench-{tab} pre code").text_content(), tab
        snippets.append(copied)
    # One session preserves the temporary fit. run_sql substitutes the local penguins CSV.
    results = parse_json_sets(run_sql("\n".join(snippets), json_output=True))
    assert len(results) == 1 and len(results[0]) == 1, "Expected one homepage prediction."
    assert round(results[0][0]["prediction"], 1) == 3932.1, results
    print("Copied and ran the homepage Train and Export SQL.")


def check_downloads(page):
    expected = {f"duckboost-{topic}-{VERSION}.zip" for topic in
                ("setup", "prepare", "regression", "classification", "tune", "export", "cowork")}
    expected.update({f"{ARCHIVE}.zip", f"{ARCHIVE}.tar.gz"})
    links = page.locator('a[href*="downloads/"]').evaluate_all("links => links.map(a => a.href)")
    assert {url.rsplit("/", 1)[-1] for url in links} == expected, links
    for url in links:
        response = page.request.get(url)
        assert response.ok and response.body() == (OUTPUT / url.rsplit("/", 1)[-1]).read_bytes(), url


def check_tuning(page, width):
    slider = page.locator("#error-margin")
    choice = page.locator("output[for=error-margin]")
    expect(slider).to_be_visible()
    expect(choice).to_contain_text("30 trees at depth 2 and rate 0.1.")
    slider.press("Home")
    expect(choice).to_contain_text("200 trees at depth 4 and rate 0.01.")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
    if width == 390:
        with page.expect_download() as saved:
            page.locator('a[download="tuning.sql"]').click()
        assert saved.value.path().read_bytes() == SCRIPT.read_bytes()
        blocks = page.locator("main pre.sql code").all_text_contents()
        assert [b.strip() for b in blocks] == [s.strip() for s in STEPS]
        # Supply a small custom grid to the actual rendered SQL. Change the
        # selection rule and confirm it is applied before evaluating test rows.
        sql = "\n".join(blocks).replace("[30, 60, 100, 200, 500]", "[15, 25]")
        sql = sql.replace("[2, 3, 4, 5]", "[3]").replace("[0.01, 0.03, 0.05, 0.1]", "[0.01, 0.07]")
        sql = sql.replace("margin_g = 5", "margin_g = 0")
        _, count, ranked, chosen, test = parse_json_sets(run_sql(sql, json_output=True))
        assert count == [{"models_to_fit": 4}] and len(ranked) == 4
        assert all(chosen[0][key] == ranked[0][key] for key in ("rounds", "depth", "rate"))
        assert test[0]["test_birds"] == 68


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
                page.goto(f"{base}/index.html")
                check_workbench(page)
            page.goto(f"{base}/vignettes/tuning.html")
            check_tuning(page, width)
            page.goto(f"{base}/vignettes/workflow.html")
            expect(page.locator('a[download="mass.sql"]')).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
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
            if width == 390:
                check_downloads(page)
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
