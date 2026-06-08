"""Pipeline-integrity tests: the cache must be idempotent (a reproducibility
guarantee the paper leans on), and the three-rater coding file must be
self-consistent."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from runner import run_one, GenerationCall, ModelSpec  # noqa: E402
from taxonomy import CATEGORIES  # noqa: E402

M = ModelSpec("anthropic", "claude-haiku-4-5", "Haiku", free_tier=False)


class _StubClient:
    """Counts how many times the 'API' is actually hit."""
    def __init__(self):
        self.calls = 0

    def generate(self, call):
        self.calls += 1
        return "```python\ndef f():\n    return 1\n```"


def test_cache_is_idempotent(tmp_path):
    client = _StubClient()
    call = GenerationCall(prompt="def f():\n", model=M, seed=0, temperature=0.0)
    r1 = run_one(call, "pid_test", "quantum", client, tmp_path)
    r2 = run_one(call, "pid_test", "quantum", client, tmp_path)  # should hit cache
    assert client.calls == 1, "second identical call must be served from cache"
    assert r1.extracted_code == r2.extracted_code == "def f():\n    return 1\n"


def test_coders_file_consistent():
    coders = json.loads((ROOT / "results" / "coders.json").read_text())
    assert "primary" in coders and len(coders) >= 2, "need the author + >=1 independent rater"
    key_sets = [set(v) for v in coders.values()]
    assert all(ks == key_sets[0] for ks in key_sets), "all raters must cover the same cells"
    for rater, codings in coders.items():
        for cell, cat in codings.items():
            assert cat in CATEGORIES, f"{rater} used unknown category {cat}"


def test_taxonomy_matches_cognitive_failure_count():
    primary = json.loads((ROOT / "results" / "taxonomy.json").read_text())["coders"]["primary"]
    # The cognitive taxonomy is coded over the 63 wrong-unitary failures.
    assert len(primary) == 63


def test_loaders_ignore_non_pilot_cache_files():
    # The paraphrase ablation writes `*_paraphrase` cache files into results/runs/;
    # the core loaders must skip any cache file whose prompt_id is not a pilot
    # prompt instead of crashing with a KeyError.
    from taxonomy import load_failures
    from analysis import load_prompts, load_runs
    assert len(load_failures()) == 63
    rows = load_runs(load_prompts())
    assert rows and all(r["prompt_id"].startswith("pilot_") for r in rows)
