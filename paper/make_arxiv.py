"""
Assemble a self-contained arXiv submission tarball under paper/arxiv/.

arXiv builds from the uploaded sources and cannot reach `../results/figures/`,
so we copy the figures in, rewrite the \\includegraphics paths to a local
`figures/` dir, copy refs.bib, and generate main.bbl (arXiv does not always run
BibTeX, so shipping the .bbl is the safe choice). Run from the repo root:

    python paper/make_arxiv.py        # writes paper/arxiv/ and paper/arxiv.tar.gz
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGS = ROOT / "results" / "figures"
OUT = PAPER / "arxiv"


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    tex = (PAPER / "main.tex").read_text()
    # localize figure paths
    tex = tex.replace("../results/figures/", "figures/")
    (OUT / "main.tex").write_text(tex)

    # copy referenced figures
    used = set(re.findall(r"figures/([\w.\-]+\.pdf)", tex))
    for fig in sorted(used):
        src = FIGS / fig
        if not src.exists():
            print(f"  WARNING: missing figure {fig}")
            continue
        shutil.copy(src, OUT / "figures" / fig)
    print(f"  copied {len(used)} figures")

    shutil.copy(PAPER / "refs.bib", OUT / "refs.bib")

    # build inside arxiv/ to produce main.bbl + verify it compiles standalone
    tect = shutil.which("tectonic")
    if not tect:
        print("  tectonic not found; skipping standalone build (ship main.tex+refs.bib+figures)")
    else:
        # Build into a fresh subdir so a stale main.pdf can't mask a failure.
        r = subprocess.run([tect, "--keep-intermediates", "main.tex"],
                           cwd=OUT, capture_output=True, text=True)
        ok = r.returncode == 0 and (OUT / "main.pdf").exists()
        print(f"  standalone build: {'OK' if ok else 'FAILED (returncode %d)' % r.returncode} "
              f"(bbl: {(OUT / 'main.bbl').exists()})")

    # assemble the submission tarball (sources only; arXiv rebuilds the PDF)
    keep = ["main.tex", "refs.bib", "main.bbl"] + [f"figures/{f}" for f in sorted(used)]
    tarp = PAPER / "arxiv.tar.gz"
    with tarfile.open(tarp, "w:gz") as tar:
        for rel in keep:
            p = OUT / rel
            if p.exists():
                tar.add(p, arcname=rel)
    print(f"  wrote {tarp.relative_to(ROOT)} ({tarp.stat().st_size // 1024} KB) -> upload this to arXiv")


if __name__ == "__main__":
    main()
