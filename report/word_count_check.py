#!/home/spaceeramaster/HPCproj_backup/.venv/bin/python3
"""
Verify strict section word counts, abstract sentence count, and forbidden-label checks
on report/main.tex against the project report guidelines.
"""

import re
import sys
from pathlib import Path

TEX_PATH = Path(__file__).resolve().parent / "main.tex"


def strip_latex(text: str) -> str:
    # Remove comments
    text = re.sub(r"(?<!\\)%.*", "", text)
    # Remove figure / table / algorithm environments completely (captions/tables/pseudocode are not prose body)
    for env in ("figure", "figure*", "table", "table*", "algorithm", "algorithm*"):
        text = re.sub(rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}", " ", text, flags=re.S)
    # Remove citations, labels, refs
    text = re.sub(r"\\(cite|label|ref|pageref|eqref)\{[^}]*\}", "", text)
    # Remove \paragraph{...} command name but keep its title text
    text = re.sub(r"\\paragraph\{([^}]*)\}", r"\1 ", text)
    # Remove formatting commands while preserving inner text
    for _ in range(3):
        text = re.sub(r"\\(textbf|textit|emph|texttt|text|mathrm)\{([^}]*)\}", r"\2", text)
    # Remove itemize/enumerate wrappers
    text = re.sub(r"\\(begin|end)\{(enumerate|itemize)\}", " ", text)
    text = re.sub(r"\\item\b", " ", text)
    # Replace LaTeX math symbols / spacing
    text = re.sub(r"\\,|\\;|\\:|~", " ", text)
    text = re.sub(r"\$([^$]*)\$", r" \1 ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", text)
    text = re.sub(r"[{}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_words(text: str) -> int:
    clean = strip_latex(text)
    if not clean:
        return 0
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'/.][A-Za-z0-9]+)*", clean))


def count_sentences(text: str) -> int:
    clean = strip_latex(text)
    # Split on sentence-ending periods (ignoring decimals like 3.10 or abbreviations like vs.)
    clean = re.sub(r"\b(vs|et al|Fig|Tab|Sec)\.", r"\1", clean)
    sents = [s.strip() for s in re.split(r"(?<!\d)\.(?!\d)\s*", clean) if s.strip()]
    return len(sents)


def main() -> int:
    src = TEX_PATH.read_text(encoding="utf-8")
    ok = True

    # Forbidden DS-X check
    ds_hits = re.findall(r"\bDS[- ]?[1-7]\b", src, flags=re.I)
    if ds_hits:
        print(f"[FAIL] Found forbidden DS-X labels in main.tex: {ds_hits}")
        ok = False
    else:
        print("[PASS] Zero DS-1..DS-7 mentions in main.tex")

    # Abstract
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, flags=re.S)
    assert m_abs, "Abstract not found"
    abs_sents = count_sentences(m_abs.group(1))
    abs_words = count_words(m_abs.group(1))
    status = "PASS" if 6 <= abs_sents <= 8 else "FAIL"
    if status == "FAIL":
        ok = False
    print(f"[{status}] 0. Abstract: {abs_sents} sentences (required: 6-8), {abs_words} words")

    # Split top-level sections
    sec_matches = list(re.finditer(r"\\section\{([^}]+)\}", src))
    sections = {}
    for idx, m in enumerate(sec_matches):
        title = m.group(1)
        start = m.end()
        end = sec_matches[idx + 1].start() if idx + 1 < len(sec_matches) else src.find("\\bibliographystyle")
        sections[title] = src[start:end]

    rules = [
        ("Introduction", 500, 1000),
        ("Objective of the Work", 100, 200),
        ("Major Contributions", 500, 1000),
        ("Performance Measuring Metrics", 1, None),
        ("Limitations and Future Scope", 200, None),
        ("Observations from the Study", 100, 200),
    ]

    for title, lo, hi in rules:
        body = sections.get(title, "")
        wc = count_words(body)
        passed = (wc >= lo) and (hi is None or wc <= hi)
        if not passed:
            ok = False
        lim = f"{lo}-{hi}" if hi else f">={lo}"
        print(f"[{'PASS' if passed else 'FAIL'}] Section '{title}': {wc} words (required: {lim})")

    # Check Section 5 per-method subsections
    res_body = sections.get("Results and Outcomes", "")
    sub_matches = list(re.finditer(r"\\subsection\{([^}]+)\}", res_body))
    print(f"\nSection 5 Per-Method Word Counts (required: 50-100 words each):")
    for idx, m in enumerate(sub_matches):
        stitle = m.group(1)
        start = m.end()
        end = sub_matches[idx + 1].start() if idx + 1 < len(sub_matches) else len(res_body)
        sub_body = res_body[start:end]
        wc = count_words(sub_body)
        passed = 50 <= wc <= 100
        if not passed:
            ok = False
        print(f"  [{'PASS' if passed else 'FAIL'}] 5.{idx+1} '{stitle}': {wc} words (required: 50-100)")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
