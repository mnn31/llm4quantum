# QMI submission package

Springer Nature **Quantum Machine Intelligence** (journal 42484) version of the
manuscript, built with the official Springer Nature LaTeX template (`sn-jnl`).

The **source of record for the science** is `../main.tex`. This folder is the
reformatted, journal-compliant copy. To regenerate it after editing the body in
`../main.tex`, run `python _assemble.py` (it ports the body verbatim and only
swaps the front/back matter, fixes figure paths, inserts the AI-use disclosure,
and adds the Statements and Declarations block).

## Build

```bash
tectonic main.tex     # -> main.pdf (23 pp). Also runs BibTeX and writes main.bbl.
```

No errors; one cosmetic overfull line. Reference style: Springer **MathPhys,
numbered** (`sn-mathphys, Numbered`).

## Files to upload to the submission portal

Upload these (the LaTeX source set — the portal compiles it):

- `main.tex`
- `main.bbl`          (ship it so the portal need not re-run BibTeX)
- `sn-jnl.cls`
- `sn-mathphys.bst`
- `refs.bib`
- `figures/fig1_pass_rate_per_model.pdf` … `fig5_stress_control.pdf` (all 5)

`main.pdf` is for your review. `sn-basic.bst`, `sn-user-manual.pdf`, and
`_assemble.py` are local helpers — **do not** upload them.

## Compliance checklist (verified against QMI instructions, June 2026)

- [x] Springer `sn-jnl` LaTeX template
- [x] Abstract 150–250 words (225), unstructured, no citations/equations
- [x] 4–6 keywords (6)
- [x] Decimal headings, ≤3 levels
- [x] "Statements and Declarations" section before the reference list
- [x] AI/LLM use documented in Methods (§3.11) per Springer Nature policy; no LLM as author
- [x] Data availability + Code availability point to the public repo

## Before you submit — 2 things only you can do

1. **Make the repo public** at submission (the manuscript says so), and mint a
   **Zenodo DOI** (Zenodo → link GitHub → create a release → DOI). Drop the DOI
   into Data availability.
2. **Reference style.** The QMI page *displays* author–year examples. We used
   numbered MathPhys (a provided, valid `sn-jnl` style for the physical-sciences
   portfolio, and what the paper's prose is written for). If an editor requests
   author–year, change the class option to `[pdflatex,sn-basic]` (drop
   `Numbered`) and rebuild — `sn-basic.bst` is already here. Production
   re-typesets references to house style on acceptance regardless.
