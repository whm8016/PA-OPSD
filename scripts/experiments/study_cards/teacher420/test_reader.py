"""Check every contrast in the offline viewer."""

import sys
from playwright.sync_api import sync_playwright
from .panel import read, root, dump, sha

src = root / sys.argv[1]
out = root / sys.argv[2]
out.mkdir()
rows = read(src / "paired.jsonl")
errors = []
file = src / "教师回复对照.html"
with sync_playwright() as pw:
    b = pw.chromium.launch(
        executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
        headless=True,
    )
    page = b.new_page(viewport={"width": 1380, "height": 920})
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(file.resolve().as_uri())
    assert not errors, errors
    assert page.locator("#choose").input_value() == "154"
    page.locator("#peer").click()
    assert page.locator("#choose").input_value() == "45"
    page.locator("#peer").click()
    assert page.locator("#choose").input_value() == "154"
    page.screenshot(path=out / "large.png", full_page=True)
    page.set_viewport_size({"width": 390, "height": 840})
    assert page.evaluate("document.documentElement.scrollWidth<=390")
    page.screenshot(path=out / "mobile.png", full_page=True)
    checks = page.evaluate("""() => {
        let n=0
        for (const r of rows) for(const k of Object.keys(data.versus)){
          sel.value=r.row;cmp.value=k; show()
          const x=[...document.querySelectorAll('.quote')].map(e=>e.textContent)
          if(x[0]!==r.views[k[2]].content || x[1]!==r.views[k[0]].content || document.documentElement.scrollWidth>390)throw Error(k+r.row)
          n++
        }
        return n
    }""")
    b.close()
assert checks == 224 and not errors, errors
dump(out / "verified.json", dict(views=checks, sha=sha(file), errors=errors))
print("verified", checks)
