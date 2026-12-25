import sys, csv
from .panel import root, sha, dump, ss, pr, ev
from playwright.sync_api import sync_playwright

folder = root / sys.argv[1]
out = root / sys.argv[2]
out.mkdir()
page_file = folder / "题对关系怎么读.html"
errors = []
with sync_playwright() as pw:
    b = pw.chromium.launch(
        executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
        headless=True,
    )
    page = b.new_page(viewport={"width": 1280, "height": 920})
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(page_file.resolve().as_uri())
    assert not errors, errors
    assert "187 对" in page.locator("#list").inner_text()
    page.locator("#other").click()
    assert (
        "方向变化" in page.locator("#list").inner_text()
        and page.locator("#choice").input_value() == "154"
    )
    page.screenshot(path=out / "sample.png")
    page.set_viewport_size({"width": 390, "height": 840})
    checks = page.evaluate("""() => people.map(x=>{
        go(x.i)
        if(!document.getElementById('current').innerText.includes('第 '+x.i+' 行')||document.documentElement.scrollWidth>390)throw Error(String(x.i))
        return document.querySelectorAll('#list article').length
    })""")
    assert checks == [len(t["candidate_ids"]) for t in ss]
    b.close()
with (folder / "题对关系与编写方式.csv").open(encoding="utf-8-sig") as f:
    records = list(csv.reader(f))[1:]
    assert len(records) == len(pr) == 591 and all(
        row[3] == pr[row[0], row[1]]["kind"] and row[8] == pr[row[0], row[1]]["shared"]
        for row in records
    )
assert not errors and sum(checks) == len(ev) == 1361
dump(
    out / "verified.json",
    dict(
        rows=len(checks),
        evidence=sum(checks),
        pairs=len(records),
        file=sha(page_file),
        errors=errors,
    ),
)
print("verified", len(checks), sum(checks))
