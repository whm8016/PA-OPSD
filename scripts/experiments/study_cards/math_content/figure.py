"""Draw a paired learner plot and intervals on a separate axis. Render local vectors."""

import html
import json
import sys
from pathlib import Path

from .compare import load, read, sha


def draw(stats, paired):
    width = 1150
    height = 684
    ink = "#172f41"
    muted = "#476173"
    grid = "#d7e1e5"
    primary = "#006e72"
    alt = "#a34a1e"
    v = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<title>相同学生和当前题条件下，数学错误与教学四维均分的关系</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Microsoft YaHei, sans-serif">',
    ]

    def text(x, y, s, size=18, fg=ink, bold=False, anchor="start"):
        v.append(
            f'<text x="{x}" y="{y}" fill="{fg}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{html.escape(str(s))}</text>'
        )

    def line(x, y, a, b, color=grid, w=1):
        v.append(
            f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{w}"/>'
        )

    def dot(x, y, r, fill, stroke):
        v.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
        )

    text(33, 50, "同一名学生，数学步骤出错的回复得分更低", 31, ink, True)
    text(
        33,
        90,
        "LongTutor 开发集    /    36 人，13 道无图题，每人 8 份同提示回复    /    Content 为四项均分（1–5 分）",
        19,
        muted,
    )
    line(33, 113, 1117, 113)
    v.append('<g id="students">')
    text(33, 154, "A    数学差值，按学生排列", 22, ink, True)
    text(33, 192, "32 人同时有两类回复，差值均为正", 18, primary, True)
    y = lambda val: 481 - val * 90
    for i in range(4):
        line(73, y(i), 465, y(i), muted if not i else grid, 1.7 if not i else 1)
        text(58, y(i) + 6, i, 17, muted, False, "end")
    for i, r in enumerate(sorted(paired, key=lambda r: r["delta"][0][4])):
        x = 82 + i * 12.1
        lo, hi = (u[4] for u in r["delta"])
        v.append(f"<g><title>题 {r['qid']}，{lo:.3f} 至 {hi:.3f}</title>")
        if hi - lo > 1e-6:
            line(x, y(lo), x, y(hi), primary, 3)
            for u in [lo, hi]:
                dot(x, y(u), 4, "white", primary)
        else:
            dot(x, y(lo), 3.6, primary, primary)
        v.append("</g>")
    text(268, 517, "学生按差值下界从低到高排序", 17, muted, False, "middle")
    v.append('</g><g id="intervals">')
    line(490, 143, 490, 524)
    text(519, 154, "B    同人平均差与按题聚类的 95% 区间", 22, ink, True)
    text(519, 192, "分组口径", 17, muted)
    text(758, 192, "人数", 17, muted, False, "end")
    text(946, 192, "分数差", 17, muted, False, "middle")
    x = lambda val: 864 + val * 136
    for t in [-0.5, 0, 0.5, 1, 1.5]:
        line(x(t), 209, x(t), 481, muted if t == 0 else grid, 1.8 if t == 0 else 1)
        text(x(t), 514, str(t).replace("-", "−"), 17, muted, False, "middle")
    groups = [
        ("数学差值", "math"),
        ("引用条件相同", "math_same_backing"),
        ("引用差值", "citation"),
        ("数学判定相同", "cite_same_math"),
    ]
    for i, (title, k) in enumerate(groups):
        s = stats[k]
        y0 = 246 + i * 66
        col = primary if i < 2 else alt
        text(519 if i % 2 == 0 else 541, y0 + 5, title, 19, col, i % 2 == 0)
        text(758, y0 + 5, s["n"], 18, ink, False, "end")
        a, b = [u[4] for u in s["ci"]]
        l, h = [u[4] for u in s["bounds"]]
        line(x(a), y0, x(b), y0, col, 2)
        for t in [a, b]:
            line(x(t), y0 - 7, x(t), y0 + 7, col, 2)
        if h > l + 1e-8:
            line(x(l), y0, x(h), y0, col, 9)
            label = f"{l:.2f}–{h:.2f}"
        else:
            dot(x(l), y0, 5, col, col)
            label = f"{l:.2f}"
        text(x((l + h) / 2), y0 - 14, label, 17, col, True, "middle")
    v.append('</g><g id="notes">')
    line(33, 545, 1117, 545)
    text(
        33,
        580,
        "数学差值为未发现明确错误减明确出错。引用差值为只引用有答对记录的异题减未通过该条件。",
        18,
    )
    text(
        33,
        616,
        "空心点连线和粗段表示缺分按 1 至 5 分计的可能范围。细线为按当前题整簇重采样一万次所得区间。",
        18,
    )
    text(
        33,
        652,
        "数学存疑的回复不进入数学对照。各行可比较人数不同，所示为相关性，无法推算干预后的提分。",
        18,
        muted,
    )
    v.append("</g></g></svg>")
    return "".join(v), width, height


def run(src, out):
    from playwright.sync_api import sync_playwright

    out.mkdir()
    stats = load(src / "summary.json")
    svg, w, h = draw(stats["comparisons"]["all"], read(src / "math.jsonl"))
    file = out / "同人配对.svg"
    file.write_text(svg, "utf8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
            headless=True,
        )
        page = browser.new_page(viewport={"width": w, "height": h})
        page.set_content(
            "<style>@page {margin:0}body{margin:0}svg{display:block}</style>" + svg
        )
        rect = page.locator("svg text").evaluate_all(
            "els=>els.map(e=>[e.textContent,...['x','y','width','height'].map(k=>e.getBBox()[k])])"
        )
        for t, x, y, d, l in rect:
            assert x >= 0 and y >= 0 and x + d <= w and y + l <= h, (t, x, y, d, l)
        for i, (u, x, y, d, l) in enumerate(rect):
            for v, a, b, e, m in rect[:i]:
                if (
                    min(x + d, a + e) - max(x, a) > 1
                    and min(y + l, b + m) - max(y, b) > 1
                ):
                    raise ValueError((u, v))
        page.screenshot(path=str(out / "同人配对.png"))
        page.pdf(
            path=str(out / "同人配对.pdf"),
            width=f"{w}px",
            height=f"{h}px",
            print_background=True,
        )
        browser.close()
    (out / "render.json").write_text(
        json.dumps(
            {
                "source": sha(Path(__file__)),
                "stats": sha(src / "summary.json"),
                "svg": sha(file),
                "labels": len(rect),
                "width": w,
                "height": h,
            },
            indent=2,
        ),
        "utf8",
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
