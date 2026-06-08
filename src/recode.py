"""
Independent cross-provider re-coding of the cognitive failures, for a genuine
inter-rater kappa. Raters from DIFFERENT providers (OpenAI, Google) each classify
every failure from the code alone, blind to the primary coding and to each other.
Cross-provider raters are less correlated than two models from one family, so the
kappa is more credible. These raters are LLMs, not humans; we report this as
automated inter-rater reliability.

Run one rater at a time (so a rate-limited provider can't block the others):
    python -u -m src.recode --rater gpt5
    python -u -m src.recode --rater gemini
Then combine whatever finished:
    python -m src.recode --combine
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from runner import load_env, build_clients, GenerationCall, ModelSpec  # noqa: E402
from taxonomy import CATEGORIES  # noqa: E402
from stats import cohen_kappa, fleiss_kappa, multirater_table  # noqa: E402

FAILURES = ROOT / "results" / "failures_for_coding.json"
TAXONOMY = ROOT / "results" / "taxonomy.json"
OUT = ROOT / "results" / "coders.json"
VALID = [c for c in CATEGORIES if c != "unclassified"]

RATERS = {
    "gpt5":     ("openai", ModelSpec("openai", "gpt-5.5", "GPT-5.5", free_tier=False), "GPT-5.5"),
    "gpt5mini": ("openai", ModelSpec("openai", "gpt-5.4-mini", "GPT-5.4 Mini", free_tier=False), "GPT-5.4 Mini"),
    "gemini":   ("gemini", ModelSpec("gemini", "gemini-2.5-flash", "Gemini 2.5 Flash"), "Gemini 2.5 Flash"),
    # cross-org raters (different labs from OpenAI) via OpenRouter
    "glm":      ("openrouter", ModelSpec("openrouter", "z-ai/glm-4.5-air:free", "GLM-4.5 Air"), "GLM-4.5 Air"),
    "nemotron": ("openrouter", ModelSpec("openrouter", "nvidia/nemotron-3-super-120b-a12b:free", "Nemotron-3 120B"), "Nemotron-3 120B"),
    "gptoss":   ("openrouter", ModelSpec("openrouter", "openai/gpt-oss-120b:free", "GPT-OSS 120B"), "GPT-OSS 120B"),
}

CODEBOOK = """CODEBOOK (assign exactly one code; use prompt_id to know which family applies):
QFT (pilot_004_qft3): F2a_gate_cluster_ordering (all H gates first, then all controlled-phase gates);
F2b_reversed_iteration_direction (iterates qubits 0->n-1 instead of n-1->0); F2c_spurious_extra_phases
(correct prefix then extra controlled-phase gates); F2_other_qft_recipe_error (other QFT error).
Parameterized rotation (pilot_002_biased_super): F3a_asymmetric_edge_case_guard (skips rotation when p in {0,1}).
Phase oracle (pilot_006_phase_oracle, pilot_009_phase_flip_010): F4a_x_conjugation_wrong_state (X-wrap moves the
flip to the wrong basis state); F4b_no_op_primitive_substitution (single-qubit Z on a |0> qubit; identity);
F4c_identity_circuit_emission (plausible recipe whose gates all cancel to identity); F4d_incoherent_thinking
(verbose/contradictory, never commits); F4_other_phase_recipe_error (other phase-oracle error).
Toffoli (pilot_010_toffoli_decomp): F5_decomposition_recipe_error (wrong primitive decomposition);
G_library_shortcut_violation (used forbidden qc.ccx). Grover (pilot_011_grover2_mark10):
F6_grover_oracle_diffusion_error (wrong oracle/diffusion). Bell |Phi-> (pilot_012_bell_phi_minus):
F7_missing_sign_flip (emitted |Phi+> recipe, omitted the sign flip). Generic (any): F3b_lsb_msb_convention;
G_wrong_gate; G_state_vector_escape; G_other_generic.
Respond with ONLY the single category code, nothing else."""


def parse_category(resp: str) -> str | None:
    # Exact full category name wins.
    for cat in sorted(VALID, key=len, reverse=True):
        if cat in resp:
            return cat
    # A subtype code with a letter (F2a, F4c) maps to that subtype.
    m = re.search(r"\bF\d[a-d]\b|\bG_\w+", resp)
    if m:
        for cat in VALID:
            if cat.startswith(m.group(0)):
                return cat
    # A bare family (F2, F4, ...) with NO subtype letter is ambiguous: map it to
    # the family's catch-all rather than silently picking the alphabetically-first
    # subtype (which biased every bare reply toward the 'a' variant).
    m2 = re.search(r"\bF(\d)\b", resp)
    if m2:
        other = f"F{m2.group(1)}_other"
        for cat in VALID:
            if cat.startswith(other):
                return cat
    return None


def run_rater(rater: str):
    provider, model, label = RATERS[rater]
    load_env()
    clients = build_clients()
    if provider not in clients:
        print(f"no client for {provider}", flush=True); sys.exit(1)
    client = clients[provider]
    failures = json.loads(FAILURES.read_text())
    out_path = ROOT / "results" / f"coder_{rater}.json"
    out: dict[str, str] = {}
    for i, rec in enumerate(failures, 1):
        prompt = (f"{CODEBOOK}\n\nprompt_id: {rec['prompt_id']}\nTask: {rec['quantum_task']}\n\n"
                  f"Generated code:\n```python\n{rec['generated_code']}\n```\n\nCategory code:")
        call = GenerationCall(prompt=prompt, model=model, seed=0, temperature=0.0, max_tokens=1024)
        try:
            cat = parse_category(client.generate(call))
        except Exception as e:
            cat = None
            print(f"  [{i}] {rec['cell_key'][:40]} ERROR {str(e)[:50]}", flush=True)
        if cat:
            out[rec["cell_key"]] = cat
        if i % 10 == 0:
            print(f"  {label}: {i}/{len(failures)} ({len(out)} coded)", flush=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"{label}: wrote {out_path.name} with {len(out)}/{len(failures)} cells", flush=True)


def combine():
    primary = json.loads(TAXONOMY.read_text())["coders"]["primary"]
    coders = {"primary": primary}
    threshold = max(1, int(0.85 * len(primary)))   # >=85% of the failure set
    for rater in RATERS:
        p = ROOT / "results" / f"coder_{rater}.json"
        if p.exists():
            d = json.loads(p.read_text())
            if len(d) >= threshold:
                coders[f"coder_{rater}"] = d
    if len(coders) < 2:
        print("No independent rater with adequate coverage; not writing coders.json.")
        return
    keys = sorted(set.intersection(*[set(v) for v in coders.values()]))
    if not keys:
        print("Raters share zero cells; not writing coders.json.")
        return
    coders = {r: {k: v[k] for k in keys} for r, v in coders.items()}
    OUT.write_text(json.dumps(coders, indent=2))
    ids = list(coders)
    print(f"Raters: {ids}  over {len(keys)} shared cells")
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            ka = cohen_kappa([coders[a][k] for k in keys], [coders[b][k] for k in keys])
            print(f"  Cohen {a} - {b} = {ka:.3f}")
    print(f"  Fleiss ({len(ids)} raters) = {fleiss_kappa(multirater_table(coders)):.3f}")
    unan = sum(1 for k in keys if len({coders[r][k] for r in ids}) == 1)
    print(f"  unanimous: {unan}/{len(keys)} = {unan/len(keys)*100:.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rater", choices=list(RATERS))
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    if a.combine:
        combine()
    elif a.rater:
        run_rater(a.rater)
    else:
        ap.error("pass --rater <name> or --combine")


if __name__ == "__main__":
    main()
