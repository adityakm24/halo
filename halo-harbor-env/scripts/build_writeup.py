"""Build the static HF Space write-up (writeup/) from ft_gemma_final_report.md and figures/.

    python halo-harbor-env/scripts/build_writeup.py      # from the competition folder
"""
import shutil
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "ft_gemma_final_report.md", ROOT / "writeup"
CSS = """
:root{--ink:#0f172a;--muted:#475569;--line:#e2e8f0;--bg:#ffffff;--code:#f1f5f9;--link:#1d4ed8}
@media (prefers-color-scheme:dark){:root{--ink:#e2e8f0;--muted:#94a3b8;--line:#334155;--bg:#0b1120;--code:#1e293b;--link:#93c5fd}}
body{background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;margin:0}
main{max-width:1000px;margin:0 auto;padding:32px 16px 80px}
h1{font-size:2rem;line-height:1.2}h2{margin-top:2.4em;border-bottom:1px solid var(--line);padding-bottom:.3em}
a{color:var(--link)}code{background:var(--code);padding:.1em .35em;border-radius:4px;font-size:.88em}
pre{background:var(--code);padding:12px;border-radius:8px;overflow-x:auto}pre code{padding:0}
table{border-collapse:collapse;display:block;overflow-x:auto;font-size:.88em;margin:1em 0}
th,td{border:1px solid var(--line);padding:6px 9px;vertical-align:top}th{background:var(--code);text-align:left}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
em{color:var(--muted)}
"""


def _fix_indent(md: str) -> str:
    """The report indents nested lists by 2 spaces (GitHub style); python-markdown needs 4. Also keep the
    header block's lines as separate lines."""
    out, fence = [], False
    for i, line in enumerate(md.split("\n")):
        if line.lstrip().startswith("```"):
            fence = not fence
        if not fence and line.startswith(" ") and line.strip():
            n = len(line) - len(line.lstrip(" "))
            line = " " * (2 * n) + line.lstrip(" ")
        if i < 6 and line.strip() and not line.startswith("#"):
            line += "  "
        out.append(line)
    return "\n".join(out)


def main():
    md = _fix_indent(SRC.read_text())
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    for f in (ROOT / "figures").glob("ftgemma_*.png"):
        shutil.copy(f, OUT / "figures" / f.name)
    shutil.copy(SRC, OUT / "report.md")
    (OUT / "index.html").write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Gemma 4 Terminal Agent</title><style>" + CSS + "</style></head><body><main>"
        + body + "<hr><p><em>Markdown source: <a href='report.md'>report.md</a></em></p></main></body></html>")
    (OUT / "README.md").write_text(
        "---\ntitle: Halo Gemma 4 Terminal Agent\nemoji: 🛰️\ncolorFrom: green\ncolorTo: gray\nsdk: static\n"
        "pinned: false\nlicense: apache-2.0\n---\n\nWrite-up for the White Circle Halo Competition (ft-gemma), "
        "team MenInBlack. See index.html.\n")
    print("built", OUT)


if __name__ == "__main__":
    main()
