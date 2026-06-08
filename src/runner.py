"""
LLM runner for the LLM4Quantum paired-prompt benchmark.

Loads paired-prompt JSON files, generates completions from a list of models,
caches every raw response, grades via eval.py, writes a summary CSV.

Provider keys come from .env:
    GOOGLE_API_KEY  — Google AI Studio (Gemini family, free tier)
    HF_TOKEN        — HuggingFace Inference API (open-weights, free tier)

CLI:
    python -m src.runner --greedy          # 1 deterministic call per (prompt, half, model)
    python -m src.runner --seeds 0 1 2     # multi-seed run (with --temperatures)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval import grade  # noqa: E402


# ─────────────────────────── env loading ───────────────────────────

def load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    placeholders = {"...", "sk-...", "sk-ant-...", "hf_...", ""}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip()
        if k.startswith("export "):          # tolerate `export FOO=bar` lines
            k = k[len("export "):].strip()
        if v in placeholders:
            continue
        # Override only when the current value is missing or empty. We can't use
        # os.environ.setdefault here: a parent process (e.g. the shell, or an
        # agent harness) often exports the var as an *empty* string, and
        # setdefault treats that as "already set" and silently keeps the blank —
        # which is exactly how the real key in .env was getting dropped and a
        # whole provider (Anthropic) vanished from every run.
        if not os.environ.get(k):
            os.environ[k] = v


# ─────────────────────────── data classes ───────────────────────────

@dataclass(frozen=True)
class ModelSpec:
    provider: str               # 'gemini' | 'hf'
    model_id: str               # provider-specific identifier
    display_name: str
    free_tier: bool = True


@dataclass
class GenerationCall:
    prompt: str
    model: ModelSpec
    seed: int = 0
    temperature: float = 0.0
    max_tokens: int = 2048
    # Optional overrides for the thinking-budget ablation. Default None keeps the
    # headline behaviour (GPT reasoning_effort=minimal, Gemini thinking_budget=0).
    reasoning_effort: str | None = None
    thinking_budget: int | None = None


@dataclass
class GenerationRecord:
    response: str
    extracted_code: str
    elapsed_seconds: float
    error: str | None = None


# ─────────────────────────── code extraction ───────────────────────────

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*)$", re.DOTALL)


def extract_code(response: str) -> str:
    """Pull the largest fenced code block, or return the raw response.

    Truncated completions often leave an *unclosed* fence (the opening ```python
    with no closing ```). Returning the whole raw response then drips prose into
    the grader and it fails as a bogus 'syntax' error. Fall back to taking
    everything after the first opening fence so a truncated answer is graded as
    the partial code it is, not as prose."""
    blocks = _CODE_BLOCK_RE.findall(response)
    if blocks:
        return max(blocks, key=len)
    m = _OPEN_FENCE_RE.search(response)
    if m:
        return m.group(1).strip()
    return response.strip()


def build_user_prompt(prompt: str) -> str:
    return (
        "Complete the following Python function.\n\n"
        "Return ONLY the complete code (imports, function signature, and body) "
        "in a single ```python ... ``` code block. No explanation outside the block.\n\n"
        f"```python\n{prompt}```\n"
    )


# ─────────────────────────── provider clients ───────────────────────────

class LLMClient(Protocol):
    def generate(self, call: GenerationCall) -> str:
        ...


class GeminiClient:
    def __init__(self, api_key: str):
        from google import genai
        self.genai = genai
        self.client = genai.Client(api_key=api_key)

    def generate(self, call: GenerationCall) -> str:
        import time
        from google.genai import types
        # Disable Gemini-2.5 "thinking" so output tokens go to code, not reasoning,
        # and so the run is reproducible. Also raise max_output to give code room.
        try:
            tb = call.thinking_budget if call.thinking_budget is not None else 0
            thinking = types.ThinkingConfig(thinking_budget=tb)
        except Exception:
            thinking = None
        config = types.GenerateContentConfig(
            temperature=call.temperature,
            max_output_tokens=max(call.max_tokens, 4096),
            seed=call.seed,
            thinking_config=thinking,
        )
        # Free-tier rate limits trip on stochastic bursts. Retry with exponential
        # backoff. Each attempt waits longer; total max wait < 60s before giving up.
        last_exc: Exception | None = None
        for attempt, wait in enumerate([0, 5, 12, 25]):
            if wait:
                time.sleep(wait)
            try:
                response = self.client.models.generate_content(
                    model=call.model.model_id,
                    contents=build_user_prompt(call.prompt),
                    config=config,
                )
                return response.text or ""
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                # Only retry on rate-limit / transient errors; fail fast on others.
                if "rate" not in msg and "429" not in msg and "quota" not in msg \
                        and "resource_exhausted" not in msg and "503" not in msg:
                    raise
        assert last_exc is not None
        raise last_exc


class AnthropicClient:
    def __init__(self, api_key: str):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key)

    def generate(self, call: GenerationCall) -> str:
        import time
        # Claude 4.x deprecated `temperature` (the model uses adaptive sampling)
        # and the SDK has no `seed`. We label each call with its (temp, seed)
        # tuple in the cache so multi-seed runs remain analyzable, while the
        # actual API call uses Anthropic-default sampling. Stochastic variance
        # across our seeds is therefore "natural" Claude variance, not a tuned
        # temperature sweep — documented in paper limitations.
        kwargs = dict(
            model=call.model.model_id,
            max_tokens=max(call.max_tokens, 4096),
            messages=[{"role": "user", "content": build_user_prompt(call.prompt)}],
        )
        # Retry with backoff on rate limits / transient errors.
        last_exc: Exception | None = None
        for wait in (0, 5, 12, 25):
            if wait:
                time.sleep(wait)
            try:
                response = self.client.messages.create(**kwargs)
                # Concatenate all text content blocks
                text = "".join(getattr(b, "text", "") for b in response.content)
                return text
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                if "rate" not in msg and "429" not in msg and "overloaded" not in msg \
                        and "529" not in msg and "503" not in msg:
                    raise
        assert last_exc is not None
        raise last_exc


class OpenAIClient:
    def __init__(self, api_key: str):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)

    def generate(self, call: GenerationCall) -> str:
        # GPT-5+ models support `reasoning_effort`. Set to minimal so we don't
        # burn the output budget on hidden reasoning, matching what we do for
        # Gemini thinking. Also keeps timing comparable across providers.
        kwargs: dict = dict(
            model=call.model.model_id,
            messages=[{"role": "user", "content": build_user_prompt(call.prompt)}],
            max_completion_tokens=max(call.max_tokens, 4096),
        )
        # GPT-5.x reject temperature/seed (a 400 BadRequestError) but DO accept
        # reasoning_effort. The old retry stripped all three on any error, which
        # silently dropped reasoning_effort and ran the model at its default
        # budget. We keep reasoning_effort across the retry and only drop the
        # parameters the model actually rejects.
        kwargs["reasoning_effort"] = call.reasoning_effort or "minimal"
        try:
            response = self.client.chat.completions.create(
                **kwargs, temperature=call.temperature, seed=call.seed)
        except Exception:
            try:
                response = self.client.chat.completions.create(**kwargs)  # keep effort
            except Exception:
                kwargs.pop("reasoning_effort", None)                     # last resort
                response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


class OpenRouterClient:
    """OpenAI-compatible client for OpenRouter. Rotates across multiple keys
    to multiply free-tier rate-limit headroom. On a per-call rate-limit, we
    fail-over to the next key automatically."""

    def __init__(self, keys: list[str]):
        from openai import OpenAI
        self.clients = [
            OpenAI(api_key=k, base_url="https://openrouter.ai/api/v1")
            for k in keys
        ]
        self._idx = 0

    def generate(self, call: GenerationCall) -> str:
        import time
        kwargs = dict(
            model=call.model.model_id,
            messages=[{"role": "user", "content": build_user_prompt(call.prompt)}],
            max_completion_tokens=max(call.max_tokens, 4096),
            temperature=call.temperature,
            seed=call.seed,
        )
        # Try each key; fail-over on rate limit / 429 / quota.
        last_exc: Exception | None = None
        for offset in range(len(self.clients)):
            client = self.clients[(self._idx + offset) % len(self.clients)]
            try:
                response = client.chat.completions.create(**kwargs)
            except Exception as e:
                msg = str(e).lower()
                last_exc = e
                if "429" in msg or "rate" in msg or "quota" in msg:
                    continue            # try next key
                # Some free models reject seed / temperature; retry once without
                if offset == 0 and ("temperature" in msg or "seed" in msg or "unsupported" in msg):
                    for k in ("temperature", "seed"):
                        kwargs.pop(k, None)
                    try:
                        response = client.chat.completions.create(**kwargs)
                    except Exception as e2:
                        last_exc = e2
                        continue
                else:
                    raise
            else:
                # success — rotate so next call starts at the next key
                self._idx = (self._idx + offset + 1) % len(self.clients)
                return response.choices[0].message.content or ""
            # If we got a response from the retry above, return it
            try:
                self._idx = (self._idx + offset + 1) % len(self.clients)
                return response.choices[0].message.content or ""
            except NameError:
                pass
        # All keys rate-limited; brief pause then re-raise so the caller can decide
        time.sleep(2)
        assert last_exc is not None
        raise last_exc


class HuggingFaceClient:
    def __init__(self, token: str):
        from huggingface_hub import InferenceClient
        self._InferenceClient = InferenceClient
        self.token = token
        self._cache: dict[str, object] = {}

    def _client(self, model_id: str):
        if model_id not in self._cache:
            self._cache[model_id] = self._InferenceClient(model=model_id, token=self.token)
        return self._cache[model_id]

    def generate(self, call: GenerationCall) -> str:
        client = self._client(call.model.model_id)
        kwargs = dict(
            messages=[{"role": "user", "content": build_user_prompt(call.prompt)}],
            # Match the >=4096 budget the other clients use. The old bare
            # call.max_tokens (2048) truncated long completions on exactly the
            # weakest open-weights model, turning recoverable answers into
            # "syntax" failures.
            max_tokens=max(call.max_tokens, 4096),
            temperature=max(call.temperature, 0.01),  # HF some providers reject 0.0
        )
        if call.seed is not None and call.temperature > 0:
            kwargs["seed"] = call.seed
        response = client.chat_completion(**kwargs)
        return response.choices[0].message.content or ""


# ─────────────────────────── cache ───────────────────────────

def cache_key(call: GenerationCall, prompt_id: str, half: str) -> str:
    h = hashlib.sha256()
    chunks = [
        prompt_id, half, call.model.provider, call.model.model_id,
        f"{call.temperature:.4f}", str(call.seed), call.prompt,
    ]
    # Only append the decoding-budget knobs when set, so two calls that differ
    # only in reasoning_effort / thinking_budget get distinct cache files. Leaving
    # them off when None keeps every existing headline cache key byte-identical.
    if call.reasoning_effort is not None:
        chunks.append(f"re={call.reasoning_effort}")
    if call.thinking_budget is not None:
        chunks.append(f"tb={call.thinking_budget}")
    for chunk in chunks:
        h.update(chunk.encode())
    return h.hexdigest()[:16]


def cache_path(call: GenerationCall, prompt_id: str, half: str, root: Path) -> Path:
    safe_model = call.model.model_id.replace("/", "__")
    fname = f"{prompt_id}__{half}__{safe_model}__t{call.temperature:.2f}_s{call.seed}__{cache_key(call, prompt_id, half)}.json"
    return root / fname


def run_one(call: GenerationCall, prompt_id: str, half: str,
            client: LLMClient, cache_root: Path) -> GenerationRecord:
    path = cache_path(call, prompt_id, half, cache_root)
    if path.exists():
        d = json.loads(path.read_text())
        return GenerationRecord(
            response=d["response"],
            extracted_code=d["extracted_code"],
            elapsed_seconds=d["elapsed_seconds"],
            error=d.get("error"),
        )

    t0 = time.time()
    error: str | None = None
    response = ""
    try:
        response = client.generate(call)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    elapsed = time.time() - t0

    extracted = extract_code(response) if response else ""
    payload = {
        "prompt_id": prompt_id,
        "half": half,
        "provider": call.model.provider,
        "model_id": call.model.model_id,
        "display_name": call.model.display_name,
        "temperature": call.temperature,
        "seed": call.seed,
        "elapsed_seconds": elapsed,
        "response": response,
        "extracted_code": extracted,
        "error": error,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return GenerationRecord(
        response=response, extracted_code=extracted,
        elapsed_seconds=elapsed, error=error,
    )


# ─────────────────────────── default model set (free tier) ───────────────────────────

PAID_MODELS = [
    ModelSpec("anthropic", "claude-opus-4-7",    "Claude Opus 4.7",   free_tier=False),
    ModelSpec("anthropic", "claude-sonnet-4-6",  "Claude Sonnet 4.6", free_tier=False),
    ModelSpec("anthropic", "claude-haiku-4-5",   "Claude Haiku 4.5",  free_tier=False),
    ModelSpec("gemini",    "gemini-2.5-flash",      "Gemini 2.5 Flash"),
    ModelSpec("gemini",    "gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite"),
    ModelSpec("openai",    "gpt-5.5",                "GPT-5.5",       free_tier=False),
    ModelSpec("openai",    "gpt-5.4-mini",           "GPT-5.4 Mini",  free_tier=False),
    ModelSpec("hf",        "Qwen/Qwen2.5-Coder-32B-Instruct", "Qwen2.5-Coder-32B"),
    ModelSpec("hf",        "meta-llama/Llama-3.3-70B-Instruct", "Llama-3.3-70B"),
]

# Diverse free OpenRouter panel — different orgs, different sizes, used for
# infrastructure testing without burning paid credits.
FREE_OPENROUTER_MODELS = [
    ModelSpec("openrouter", "google/gemma-4-31b-it:free",                          "Gemma 4 31B"),
    ModelSpec("openrouter", "openai/gpt-oss-120b:free",                            "GPT-OSS 120B"),
    ModelSpec("openrouter", "nvidia/nemotron-3-super-120b-a12b:free",              "Nemotron-3 Super 120B"),
    ModelSpec("openrouter", "minimax/minimax-m2.5:free",                           "MiniMax M2.5"),
    ModelSpec("openrouter", "z-ai/glm-4.5-air:free",                               "GLM-4.5 Air"),
]

DEFAULT_MODELS = PAID_MODELS


def build_clients() -> dict[str, LLMClient]:
    clients: dict[str, LLMClient] = {}
    if os.getenv("ANTHROPIC_API_KEY"):
        clients["anthropic"] = AnthropicClient(os.environ["ANTHROPIC_API_KEY"])
    if os.getenv("GOOGLE_API_KEY"):
        clients["gemini"] = GeminiClient(os.environ["GOOGLE_API_KEY"])
    if os.getenv("OPENAI_API_KEY"):
        clients["openai"] = OpenAIClient(os.environ["OPENAI_API_KEY"])
    if os.getenv("HF_TOKEN"):
        clients["hf"] = HuggingFaceClient(os.environ["HF_TOKEN"])
    # OpenRouter rotation: collect ROUTER1..N keys
    router_keys = [
        os.environ[k] for k in sorted(os.environ.keys())
        if k.startswith("ROUTER") and k.endswith("_API_KEY") and os.environ[k].strip()
    ]
    if router_keys:
        clients["openrouter"] = OpenRouterClient(router_keys)
    return clients


# ─────────────────────────── main ───────────────────────────

def iter_calls(prompts_dir: Path, models, seeds, temps):
    for path in sorted(prompts_dir.glob("*.json")):
        pair = json.loads(path.read_text())
        for half in ("quantum", "classical"):
            spec = pair[half]
            for model in models:
                for temp in temps:
                    seed_set = [0] if temp == 0.0 else seeds
                    for seed in seed_set:
                        yield pair["id"], half, spec, model, GenerationCall(
                            prompt=spec["prompt"], model=model, seed=seed, temperature=temp,
                        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts-dir", default="data/prompts/pilot")
    p.add_argument("--cache-dir", default="results/runs")
    p.add_argument("--summary", default="results/summary.csv")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--temperatures", nargs="+", type=float, default=[0.0, 0.7])
    p.add_argument("--greedy", action="store_true",
                   help="Single deterministic pass: temp=0, one seed per model.")
    p.add_argument("--free-only", action="store_true",
                   help="Use FREE_OPENROUTER_MODELS only (no paid API spend).")
    p.add_argument("--paid-only", action="store_true",
                   help="Use PAID_MODELS only (the headline panel).")
    args = p.parse_args()

    if args.greedy:
        args.seeds = [0]
        args.temperatures = [0.0]

    load_env()
    clients = build_clients()
    if not clients:
        print("No LLM clients available. Populate .env with at least one provider key.")
        sys.exit(1)
    print(f"Active providers: {', '.join(clients.keys())}")

    if args.free_only:
        model_pool = FREE_OPENROUTER_MODELS
    elif args.paid_only:
        model_pool = PAID_MODELS
    else:
        model_pool = PAID_MODELS + FREE_OPENROUTER_MODELS
    available_models = [m for m in model_pool if m.provider in clients]
    print(f"Models in this run ({len(available_models)}): {[m.display_name for m in available_models]}")

    prompts_dir = ROOT / args.prompts_dir
    cache_root = ROOT / args.cache_dir
    summary_path = ROOT / args.summary
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for prompt_id, half, spec, model, call in iter_calls(
        prompts_dir, available_models, args.seeds, args.temperatures
    ):
        client = clients[model.provider]
        rec = run_one(call, prompt_id, half, client, cache_root)
        if rec.error:
            grade_msg, grade_class = f"API_ERROR: {rec.error[:120]}", "api_error"
        elif not rec.extracted_code.strip():
            grade_msg, grade_class = "EMPTY_RESPONSE", "empty"
        else:
            r = grade(rec.extracted_code, spec["entry_point"], spec["test"])
            grade_msg, grade_class = r.short(), r.error_class
        print(f"  {prompt_id:30s} {half:9s} {model.display_name:24s} "
              f"t={call.temperature:.1f} s={call.seed} "
              f"({rec.elapsed_seconds:5.2f}s) -> {grade_msg}")
        rows.append({
            "prompt_id": prompt_id, "half": half,
            "provider": model.provider, "model": model.display_name,
            "temperature": call.temperature, "seed": call.seed,
            "grade_class": grade_class, "grade_message": grade_msg,
            "elapsed_seconds": round(rec.elapsed_seconds, 3),
        })

    if rows:
        with summary_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSummary: {summary_path}")

        # Quick aggregate
        from collections import Counter
        by_model_pass = Counter()
        by_model_total = Counter()
        for r in rows:
            by_model_total[(r["model"], r["half"])] += 1
            if r["grade_class"] == "ok":
                by_model_pass[(r["model"], r["half"])] += 1
        print("\nPass rates per (model, half):")
        for k in sorted(by_model_total.keys()):
            n, d = by_model_pass[k], by_model_total[k]
            print(f"  {k[0]:24s} {k[1]:9s} {n}/{d}")


if __name__ == "__main__":
    main()
