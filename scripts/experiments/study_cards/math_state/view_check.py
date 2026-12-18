"""Exercise a saved, local-only draft comparison. Requires isolated Playwright Chromium."""
from playwright.sync_api import sync_playwright
from .common import checked, data, dump


def run(out, view, reading, panel):
    html = checked(view, "逐稿对照.html")
    expected = {(r["i"], r["order"], r["arm"]): r for r in data.read_jsonl(checked(reading, "paired.jsonl"))}
    cases = data.read_jsonl(checked(panel,"samples.jsonl"))
    checked_rows = 0
    errors, external = [], []
    with sync_playwright() as player:
        browser = player.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width":1360,"height":960}, offline=True, locale="zh-CN")
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda req: None if req.url == html.resolve().as_uri() or req.url.startswith("file:") else external.append(req.url))
        page.goto(html.resolve().as_uri())
        assert not errors, errors
        page.screenshot(path=out/"desktop.png", full_page=True)
        for case in cases:
            i = case["i"]
            page.select_option("#pick", str(i))
            for order in ("forward", "reverse"):
                page.click("#"+order)
                actual = page.locator(".draft").all_text_contents()
                assert len(actual) == 4
                marks = page.locator("#compare .verdict").all_text_contents()
                reasons = page.locator("#compare .crit").all_text_contents()
                for j, arm in enumerate(["raw", "math", "own", "swap"]):
                    row = expected[i,order,arm]
                    assert row["draft"] == actual[j] and row["reason"] == reasons[j]
                    assert row["pass_all"] == (marks[j] == "通过")
                    checked_rows += 1
                shown = case["visible"] if order == "forward" else case["visible"][::-1]
                assert shown == page.locator("#records .raw").all_text_contents()
                rendered = page.locator("#tokens").text_content().removesuffix("⟨停止⟩")
                assert rendered == actual[0] and "\ufffd" not in rendered
                assert page.locator("#tokens span.role").count() == 16
                assert page.locator("#tokens span.cite").count() == 2
        page.click("#next")
        assert page.input_value("#pick") == str(cases[0]["i"])
        page.click("#prev")
        assert page.input_value("#pick") == str(cases[-1]["i"])
        page.set_viewport_size({"width":390,"height":860})
        page.select_option("#pick", "66")
        page.screenshot(path=out/"mobile.png")
        for element in ("#evidence", "#lookup"):
            page.click(element+" summary")
        for width in (360,390,768,890,1280):
            page.set_viewport_size({"width":width,"height":920})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        assert not errors and not external, (errors, external)
        version = browser.version
        browser.close()
    assert checked_rows == len(expected) == 184
    report = dict(html_sha=data.digest(html),browser=version,drafts=checked_rows,orders=46,
                  errors=errors,external_requests=external,widths=[360,390,768,890,1280])
    dump(out/"results.json", report)
    print(report)
