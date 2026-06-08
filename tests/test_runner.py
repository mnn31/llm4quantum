"""Unit tests for src/runner.py — code extraction, cache keying, and the
.env override fix (an inherited empty var must not shadow the real key)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from runner import (  # noqa: E402
    extract_code, build_user_prompt, cache_key, load_env,
    GenerationCall, ModelSpec,
)

M = ModelSpec("anthropic", "claude-haiku-4-5", "Haiku", free_tier=False)


def test_extract_fenced_python():
    resp = "blah\n```python\nx = 1\n```\ntrailing"
    assert extract_code(resp) == "x = 1\n"


def test_extract_picks_largest_block():
    resp = "```python\nsmall\n```\nmid\n```python\nthe_bigger_block = 2\nmore = 3\n```"
    assert "the_bigger_block" in extract_code(resp)


def test_extract_no_fence_returns_stripped():
    assert extract_code("   raw code   ") == "raw code"


def test_extract_unclosed_fence_returns_code_not_prose():
    # Truncated completion: opening fence, no closing fence. Must return the code
    # after the fence, not the surrounding prose (which would grade as garbage).
    resp = "Here is the code:\n```python\ndef f():\n    return 1\n"
    out = extract_code(resp)
    assert "def f()" in out and "Here is the code" not in out


def test_cache_key_deterministic_and_sensitive():
    c1 = GenerationCall(prompt="p", model=M, seed=0, temperature=0.0)
    c2 = GenerationCall(prompt="p", model=M, seed=0, temperature=0.0)
    assert cache_key(c1, "pid", "quantum") == cache_key(c2, "pid", "quantum")
    # any coordinate change must change the key
    assert cache_key(c1, "pid", "quantum") != cache_key(c1, "pid", "classical")
    c3 = GenerationCall(prompt="p", model=M, seed=1, temperature=0.0)
    assert cache_key(c1, "pid", "quantum") != cache_key(c3, "pid", "quantum")


def test_cache_key_separates_reasoning_budget():
    # Regression: an ablation call differing only in reasoning_effort / thinking_budget
    # must NOT collide with the headline call, but a None-budget call must keep the
    # exact same key as before (so existing caches stay valid).
    base = GenerationCall(prompt="p", model=M, seed=0, temperature=0.0)
    none = GenerationCall(prompt="p", model=M, seed=0, temperature=0.0,
                          reasoning_effort=None, thinking_budget=None)
    high = GenerationCall(prompt="p", model=M, seed=0, temperature=0.0, reasoning_effort="high")
    tb = GenerationCall(prompt="p", model=M, seed=0, temperature=0.0, thinking_budget=4096)
    assert cache_key(base, "pid", "quantum") == cache_key(none, "pid", "quantum")
    assert cache_key(base, "pid", "quantum") != cache_key(high, "pid", "quantum")
    assert cache_key(base, "pid", "quantum") != cache_key(tb, "pid", "quantum")
    assert cache_key(high, "pid", "quantum") != cache_key(tb, "pid", "quantum")


def test_build_user_prompt_contains_task():
    assert "def foo()" in build_user_prompt("def foo():\n")


def test_load_env_overrides_empty_inherited(tmp_path, monkeypatch):
    # Regression for the setdefault bug: an inherited *empty* var was shadowing
    # the real key in .env.
    monkeypatch.setenv("LLM4Q_TEST_KEY", "")
    env = tmp_path / ".env"
    env.write_text("LLM4Q_TEST_KEY=the-real-value\n")
    load_env(env)
    assert os.environ["LLM4Q_TEST_KEY"] == "the-real-value"


def test_load_env_skips_placeholder(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM4Q_TEST_KEY2", raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM4Q_TEST_KEY2=...\n")   # placeholder must be ignored
    load_env(env)
    assert os.environ.get("LLM4Q_TEST_KEY2") in (None, "")
