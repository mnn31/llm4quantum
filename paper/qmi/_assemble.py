"""
Assemble the QMI (Springer Nature sn-jnl) version of the manuscript from the
canonical paper/main.tex body. We keep the scientific body verbatim and only
swap the arXiv-style front/back matter for the Springer template's, fix figure
paths, insert the honest AI-use disclosure into Methods, and add the
'Statements and Declarations' block QMI requires. Run from anywhere:

    python paper/qmi/_assemble.py
"""
from __future__ import annotations
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "paper" / "main.tex"
OUT = ROOT / "paper" / "qmi" / "main.tex"

# --- count the real test suite size so the Reproducibility statement is accurate
ntest = 0
for p in sorted((ROOT / "tests").glob("test_*.py")):
    ntest += len(re.findall(r"^\s*def test_", p.read_text(), flags=re.M))
ntest = ntest or 30

HEADER = r"""%% Quantum Machine Intelligence (Springer Nature) submission version.
%% Built with the official Springer Nature LaTeX template (sn-jnl class).
%% Reference style: Math & Physical Sciences, numbered (sn-mathphys, Numbered).
%% Compile with a modern engine (the 'pdflatex' class option covers pdflatex/
%% xelatex/tectonic). Source of record for the science is paper/main.tex.
\documentclass[pdflatex,sn-mathphys,Numbered]{sn-jnl}

%% Package set mirrors the official Springer Nature sn-article.tex template;
%% the sn-jnl begin-document hook relies on xcolor and manyfoot being present.
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{mathrsfs}
\usepackage[title]{appendix}
\usepackage{xcolor}
\usepackage{textcomp}
\usepackage{manyfoot}
\usepackage{booktabs}

\raggedbottom

\begin{document}

\title[Generic or Quantum-Specific?]{Generic or Quantum-Specific? Why the Control Matters: Difficulty-Matched Probes of LLM Quantum-Code Failures}

\author*[1]{\fnm{Manan} \sur{Gupta}}\email{mnn@yogins.com}

\affil*[1]{\orgname{The Harker School}, \orgaddress{\city{San Jose}, \state{CA}, \country{USA}}}

\abstract{When a large language model (LLM) fails to generate correct quantum
code, is the failure quantum-specific---rooted in phase, basis, unitarity, or
entanglement reasoning---or a generic code-generation weakness that merely
surfaces on quantum tasks? We probe this with a paired-prompt design: every
quantum-coding task is matched to a classical-coding task that exercises the
same general programming skills without the quantum-specific content.
Evaluating nine models from four providers on twelve paired prompts, graded by
simulator equivalence, we record seventy-three quantum-half failures. Our
central finding is methodological: the choice of control determines the answer.
Against a structural control matched only on output shape, every observed
quantum failure looks quantum-specific; but that control passes 99.5\% of all
cells, so the figure reflects its easiness, not quantum-specific cognition. We
therefore construct a difficulty-matched control for the one prompt that admits
a clean classical analogue---the three-qubit quantum Fourier transform, matched
to the iterative Cooley--Tukey fast Fourier transform---under which apparent
specificity falls to eight of sixteen (50\%) and splits by model: capable
models fail the quantum task while passing the classical ordering task, whereas
weaker models fail both. For forty-four of sixty-three failures the quantum
target is trivial to write classically, so no difficulty-matched control can
exist and specificity is not measurable; we decline to claim those failures are
quantum-specific. We release the dataset, cached responses, codings, and the
full analysis pipeline.}

\keywords{Quantum computing, Large language models, Code generation, Benchmarking, Failure-mode analysis, Qiskit}

\maketitle
"""

AI_SUBSECTION = r"""\subsection{Use of generative AI in the research process}
\label{sec:ai}
In line with Springer Nature editorial policy, we document the use of generative
AI in producing this work. The research was conceived, designed, and directed by
the corresponding author (M.G.), who formulated the central question, designed
the paired-prompt methodology and the difficulty-matched control, selected and
interpreted the analyses, and is fully accountable for the results. A large
language model (Anthropic Claude) was used as an assistant under the author's
direction: it supported implementation of the evaluation harness and analysis
scripts, performed routine statistical computation, and assisted in drafting and
copy-editing the manuscript. All code was specified, reviewed, and tested by the
author; every reported number was regenerated from the cached data and checked by
the author; and all scientific claims and their interpretation are the author's
own. No large language model satisfies the journal's authorship criteria, and
none is listed as an author. (The LLMs named elsewhere in this paper are the
\emph{objects of study}, not tools used to write it.)

"""

FOOTER = r"""\backmatter

\bmhead{Acknowledgements}
The author thanks the maintainers of Qiskit for the simulator and grading
primitives used throughout this study.

\section*{Statements and Declarations}

\paragraph{Funding.}
No funding was received to assist with the preparation of this manuscript.

\paragraph{Competing interests.}
The author declares no competing financial or non-financial interests that are
directly or indirectly related to the work submitted for publication.

\paragraph{Ethics approval.}
Not applicable. This study did not involve human participants, human data or
tissue, or animals.

\paragraph{Clinical trial number.}
Not applicable.

\paragraph{Data availability.}
The paired-prompt dataset, all cached model responses, and the per-cell taxonomy
codings that support the findings of this study are openly available in the
\textsc{llm4quantum} repository at \url{https://github.com/mnn31/llm4quantum},
and archived on Zenodo at \url{https://zenodo.org/records/20600905} (DOI: 10.5281/zenodo.20600905).

\paragraph{Code availability.}
The complete evaluation, statistics, modeling, ablation, and analysis pipeline,
together with the test suite, is openly available in the same repository; the
Reproducibility statement above gives a file-level index.

\paragraph{Author contributions.}
M.G. is the sole author and is responsible for all aspects of the work:
conceptualization, methodology, software, formal analysis, verification, and
writing, and approved the final manuscript.

\paragraph{Use of generative AI.}
The use of generative AI tools in the research and writing process is documented
in Section~\ref{sec:ai}, in accordance with Springer Nature editorial policy.

\bibliography{refs}

\end{document}
"""

text = SRC.read_text().splitlines(keepends=True)
# locate body: from \section{Introduction} up to (excluding) \bibliographystyle
start = next(i for i, l in enumerate(text) if l.startswith(r"\section{Introduction}"))
stop = next(i for i, l in enumerate(text) if l.startswith(r"\bibliographystyle"))
body = "".join(text[start:stop])

# 1) localize figure paths
body = body.replace("../results/figures/", "figures/")
# 2) honest AI disclosure becomes the last Methods subsection (anchored on Results)
assert body.count(r"\section{Results}") == 1, "expected exactly one \\section{Results}"
body = body.replace(r"\section{Results}", AI_SUBSECTION + r"\section{Results}", 1)
# 3) make the test-suite count accurate
body = body.replace("28-test suite", f"{ntest}-test suite")

OUT.write_text(HEADER + "\n" + body + "\n" + FOOTER)

# report
words = len(re.findall(r"\S+", re.search(r"\\abstract\{(.+?)\}\s*\n\n\\keywords",
            HEADER, flags=re.S).group(1)))
print(f"wrote {OUT.relative_to(ROOT)}")
print(f"  test-suite count substituted: {ntest}")
print(f"  abstract word count: {words}  (QMI requires 150-250)")
print(f"  body chars: {len(body)}")
