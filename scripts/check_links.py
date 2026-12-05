"""Check every external link in the repository's text files and write results/audit/links.json.

Usage: uv run python scripts/check_links.py

Global context: part of the independent audit (reports/reviews/review-3.md). `tfviz numbers` reads the summary counts
from results/audit/links.json (keys links_*, anchors_*), so the review's link numbers are generated, not typed.

Classification of each URL (fragment removed, fetched once with GET, redirects followed):
- ok: final status 2xx;
- refused: 401/403/429, i.e. the server answered but refuses automated clients (common for DOI landing pages);
- broken: 404/410, any other 4xx/5xx, or a network error.
For URLs with a #fragment whose page loaded, the fragment is looked up as an id/name attribute in the static HTML
(GitHub renders markdown heading ids with a "user-content-" prefix). A fragment that is not found may still exist if
the page builds its ids with JavaScript, so those are listed for manual checking rather than called broken.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "audit" / "links.json"
EXTS = {".md", ".typ", ".bib", ".py", ".ts", ".svelte", ".yaml", ".toml"}  # text files that carry citations
SKIP_PREFIXES = ("results/", "web/src/data/")  # generated data; their URLs come from the sources scanned here
URL_RE = re.compile(r"https?://[^\s<>\"'`)\]}|\\]+")  # stops at whitespace, quotes and closing brackets
SKIP_HOSTS = ("localhost", "127.0.0.1", "example.com", "example.org")
UA = "Mozilla/5.0 (compatible; repo-link-check/1.0)"  # generic client name; no personal data is sent


def tracked_files() -> list[Path]:
    """Files under version control (git ls-files) with a text extension, minus generated data."""
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / p for p in out.splitlines() if Path(p).suffix in EXTS and not p.startswith(SKIP_PREFIXES)]


def extract_urls(files: list[Path]) -> dict[str, list[str]]:
    """Map each URL (trailing punctuation stripped) to the files that contain it."""
    found: dict[str, set[str]] = {}
    for f in files:
        for u in URL_RE.findall(f.read_text(encoding="utf-8", errors="ignore")):
            u = u.rstrip(".,;:*_")  # markdown emphasis and sentence punctuation are not part of a URL
            if "{" in u or any(h in u.split("/")[2] for h in SKIP_HOSTS):
                continue  # template placeholders and local addresses
            found.setdefault(u, set()).add(str(f.relative_to(ROOT)).replace("\\", "/"))
    return {u: sorted(v) for u, v in sorted(found.items())}


def fetch(url: str) -> dict:
    """GET one page (no fragment); return status, final URL and, for HTML, the body for anchor lookups."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:  # urlopen follows redirects
            ctype = r.headers.get("Content-Type", "")
            body = r.read(30_000_000).decode("utf-8", "ignore") if "html" in ctype else ""
            return {"status": r.status, "final": r.geturl(), "body": body}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "final": url, "body": ""}
    except Exception as e:  # DNS failure, timeout, TLS error
        return {"status": None, "final": url, "body": "", "error": type(e).__name__}


def classify(status: int | None) -> str:
    if status is not None and 200 <= status < 300:
        return "ok"
    if status in (401, 403, 429):
        return "refused"
    return "broken"


def anchor_found(body: str, frag: str) -> bool:
    """Is `frag` an id or name attribute in the static HTML (also GitHub's user-content- form)?"""
    for cand in (frag, f"user-content-{frag.lower()}"):
        if re.search(r'(id|name)=["\']' + re.escape(cand) + r'["\']', body):
            return True
    return False


def main() -> int:
    urls = extract_urls(tracked_files())
    bases = sorted({u.split("#")[0] for u in urls})
    with ThreadPoolExecutor(max_workers=12) as ex:
        pages = dict(zip(bases, ex.map(fetch, bases)))
    items = []
    for u, where in urls.items():
        base, _, frag = u.partition("#")
        p = pages[base]
        item = {"url": u, "files": where, "status": p["status"], "class": classify(p["status"])}
        if "error" in p:
            item["error"] = p["error"]
        if frag and item["class"] == "ok":
            item["anchor_found"] = anchor_found(p["body"], frag)
        items.append(item)
    anchors = [i for i in items if "anchor_found" in i]
    summary = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_urls": len(items),
        "ok": sum(i["class"] == "ok" for i in items),
        "refused": sum(i["class"] == "refused" for i in items),
        "broken": sum(i["class"] == "broken" for i in items),
        "anchors_checked": len(anchors),
        "anchors_found": sum(i["anchor_found"] for i in anchors),
        "items": items,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print({k: v for k, v in summary.items() if k != "items"})
    for i in items:
        if i["class"] != "ok" or i.get("anchor_found") is False:
            print(i["class"], i["status"], i.get("anchor_found", ""), i["url"], i["files"][:2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
