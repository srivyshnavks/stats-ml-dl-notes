#!/usr/bin/env python3
"""Convert Obsidian [[wikilinks]] in docs/ to standard Markdown links for MkDocs.

MkDocs (with --strict) doesn't understand Obsidian's [[...]] syntax, so before
building we rewrite them to standard relative links. Run this from the repo root
whenever you copy new/updated notes into docs/:

    python scripts/convert_wikilinks.py

Supported forms:
    [[Some Note]]           ->  [Title](Some Note.md)
    [[Some Note#Section]]   ->  [Section](Some Note.md#slug)
    [[#Section]]            ->  [Section](#slug)   (same-page link)
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

WIKILINK = re.compile(r"\[\[([^\]\n|]+)(?:\|([^\]\n]+))?\]\]")

# Anchor links whose text doesn't exactly match a heading. Keys are the text
# inside [[#...]]; values are the actual heading they should point to.
ANCHOR_OVERRIDES = {
    "5.2 Pearson vs. Spearman on data with an outlier": "5.2 Pearson vs. Spearman with a Single Outlier",
    "5.2 Linearity with dependent variables": "5.2 Linearity of Expectation with Dependent Variables",
    "10.3 Bayesian CTR smoothing": "10.3 Bayesian CTR Smoothing (Beta-Binomial)",
    "5.1 Rare Disease Test": "5.1 Rare Disease Test (Base-Rate Fallacy)",
    "6 Overdispersion": "7. Overdispersion (When Poisson Isn't Enough)",
}


def slugify(value: str) -> str:
    """Replicate Python-Markdown's default heading slugification."""
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^\w\s-]", "", value).strip().lower()
    return re.sub(r"[-\s]+", "-", value)


def strip_markdown(value: str) -> str:
    """Remove inline math/code/emphasis markers for display text."""
    return re.sub(r"[`*_$\\]", "", value).strip()


def parse(path: Path):
    text = path.read_text(encoding="utf-8")
    title = None
    headings = []  # (raw_text, slug)
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
        if m:
            raw = m.group(1)
            if title is None and line.startswith("# "):
                title = strip_markdown(raw)
            headings.append((raw, slugify(raw)))
    return text, title, headings


def resolve_anchor(anchor: str, headings):
    """Return (slug, display_text) for an anchor in a page, or None."""
    slug = slugify(anchor)
    for raw, s in headings:
        if s == slug:
            return s, strip_markdown(raw)
    if anchor in ANCHOR_OVERRIDES:
        corrected = ANCHOR_OVERRIDES[anchor]
        cs = slugify(corrected)
        for raw, s in headings:
            if s == cs:
                return s, strip_markdown(corrected)
    return None, None


def main() -> None:
    docs = Path("docs")
    files = sorted(docs.rglob("*.md"))

    titles: dict[str, str] = {}
    headings_by_stem: dict[str, list] = {}
    contents: dict[Path, str] = {}
    for p in files:
        text, title, headings = parse(p)
        titles[p.stem] = title or p.stem
        headings_by_stem[p.stem] = headings
        contents[p] = text

    for p in files:
        stem = p.stem

        def replace(m):
            target = m.group(1).strip()
            alias = m.group(2)
            fname, _, anchor = target.partition("#")

            if not fname:  # [[#Heading]]
                resolved = resolve_anchor(anchor, headings_by_stem.get(stem, []))
                if resolved is None:
                    print(f"  ! unresolved anchor in {p}: [[#{anchor}]]")
                    return m.group(0)
                slug, display = resolved
                return f"[{alias or display}](#{slug})"

            if fname not in titles:  # [[UnknownFile]]
                print(f"  ! unknown target in {p}: [[{fname}]]")
                return m.group(0)

            url = f"{fname}.md"
            display = titles[fname]
            if anchor:  # [[File#Heading]]
                resolved = resolve_anchor(anchor, headings_by_stem.get(fname, []))
                if resolved is None:
                    print(f"  ! unresolved anchor in {p}: [[{fname}#{anchor}]]")
                    return m.group(0)
                slug, display = resolved
                url += f"#{slug}"
            return f"[{alias or display}]({url})"

        new_text = WIKILINK.sub(replace, contents[p])
        if new_text != contents[p]:
            p.write_text(new_text, encoding="utf-8")
            print(f"converted {p}")

    print("done.")


if __name__ == "__main__":
    main()
