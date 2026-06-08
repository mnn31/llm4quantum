"""
QuantumCodeAgent — minimal simulator-feedback agent for the closing demo.

Per the protocol, this is *demonstrative*, not the paper's main contribution.
It shows that wrapping the LLM in a feedback loop recovers some failure
categories more than others.

Loop:
  round 0: single-shot generation (same as runner)
  round N: feed back the grader's error message, ask for a corrected version
  stop on first PASS or after `max_rounds` total rounds (counting round 0)

For each (prompt, half, model) we record the rounds list, with code + pass/fail
+ error per round. Aggregating over the failing baseline cells, we report the
agent's per-round pass rate, which is the "uplift" headline of the demo.

Supports three back-ends:
  --provider openrouter    free-tier panel (default; rate-limited)
  --provider anthropic     Claude family (Opus/Sonnet/Haiku — paid)
  --provider openai        GPT family (paid)

Run on whichever fits the budget. Cache architecture means previously-completed
cells skip the API on rerun.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval import grade
from runner import (
    build_clients, build_user_prompt, extract_code,
    ModelSpec, FREE_OPENROUTER_MODELS, PAID_MODELS, load_env,
)

PROMPTS_DIR = ROOT / "data" / "prompts" / "pilot"
AGENT_DIR = ROOT / "results" / "agent_runs"


# Recommended agent panels per provider (curated for cost / signal balance).
AGENT_PANELS: dict[str, list[ModelSpec]] = {
    "openrouter": FREE_OPENROUTER_MODELS,
    "anthropic": [m for m in PAID_MODELS if m.provider == "anthropic"
                  and "haiku" in m.model_id.lower()],
    "anthropic-full": [m for m in PAID_MODELS if m.provider == "anthropic"],
    "openai": [m for m in PAID_MODELS if m.provider == "openai"],
}


@dataclass
class Round:
    idx: int
    code: str
    passed: bool
    error_class: str
    error_message: str
    raw_response: str


@dataclass
class AgentRun:
    prompt_id: str
    half: str
    model: str
    seed: int
    max_rounds: int
    rounds: list[Round]
    final_pass: bool
    first_pass_round: int | None  # round index of first pass, or None


# ---------- core agent loop ----------

REPAIR_INSTRUCTION = (
    "Your previous attempt failed.\n\n"
    "Test result: {error_class}\n"
    "Error message:\n{error_message}\n\n"
    "Please review your previous code in light of this feedback and produce a "
    "corrected complete implementation. Return ONLY the complete code (imports, "
    "function signature, and body) in a single ```python ... ``` code block."
)


def _agent_cache_key(prompt_id: str, half: str, model_id: str, seed: int) -> str:
    h = hashlib.sha256()
    for part in (prompt_id, half, model_id, str(seed), "agent_v1"):
        h.update(part.encode())
    return h.hexdigest()[:16]


def _call_openai_compatible(client_obj, model_id: str, messages: list, seed: int):
    """Single chat-completion call against an OpenAI-compatible client."""
    kwargs = dict(model=model_id, messages=messages,
                  temperature=0.7, max_completion_tokens=4096)
    try:
        return client_obj.chat.completions.create(**kwargs, seed=seed)
    except TypeError:
        return client_obj.chat.completions.create(**kwargs)


def _call_anthropic(client_obj, model_id: str, messages: list):
    """Single messages call against the Anthropic SDK (no seed, no temperature
    on Claude 4.x)."""
    response = client_obj.messages.create(
        model=model_id, max_tokens=4096, messages=messages,
    )
    return response


def run_agent_one(prompts: dict, prompt_id: str, half: str, model: ModelSpec,
                  client, seed: int = 0, max_rounds: int = 3) -> AgentRun:
    spec = prompts[prompt_id][half]
    cache_path = AGENT_DIR / (
        f"{prompt_id}__{half}__{model.model_id.replace('/', '__')}__s{seed}__"
        f"{_agent_cache_key(prompt_id, half, model.model_id, seed)}.json"
    )
    if cache_path.exists():
        d = json.loads(cache_path.read_text())
        return AgentRun(
            prompt_id=d["prompt_id"], half=d["half"], model=d["model"],
            seed=d["seed"], max_rounds=d["max_rounds"],
            rounds=[Round(**r) for r in d["rounds"]],
            final_pass=d["final_pass"], first_pass_round=d["first_pass_round"],
        )

    messages = [{"role": "user", "content": build_user_prompt(spec["prompt"])}]
    rounds: list[Round] = []
    final_pass = False
    first_pass_round = None

    for r_idx in range(max_rounds + 1):
        try:
            if model.provider == "anthropic":
                response = _call_anthropic(client.client, model.model_id, messages)
                text = "".join(getattr(b, "text", "") for b in response.content)
            elif model.provider == "openrouter":
                # OpenRouter rotates across keys (client.clients is a list)
                response = _call_openai_compatible(
                    client.clients[r_idx % len(client.clients)],
                    model.model_id, messages, seed,
                )
                text = response.choices[0].message.content or ""
            elif model.provider == "openai":
                response = _call_openai_compatible(
                    client.client, model.model_id, messages, seed,
                )
                text = response.choices[0].message.content or ""
            else:
                raise ValueError(f"Unsupported provider for agent: {model.provider}")
        except Exception as e:
            rounds.append(Round(idx=r_idx, code="", passed=False,
                                error_class="api_error",
                                error_message=str(e)[:500], raw_response=""))
            break

        code = extract_code(text)
        result = grade(code, spec["entry_point"], spec["test"])
        rounds.append(Round(
            idx=r_idx, code=code, passed=result.passed,
            error_class=result.error_class,
            error_message=result.error_message[:600],
            raw_response=text[:2500],
        ))

        if result.passed:
            final_pass = True
            first_pass_round = r_idx
            break

        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": REPAIR_INSTRUCTION.format(
            error_class=result.error_class,
            error_message=result.error_message[:500],
        )})

    run = AgentRun(
        prompt_id=prompt_id, half=half, model=model.display_name,
        seed=seed, max_rounds=max_rounds,
        rounds=rounds, final_pass=final_pass, first_pass_round=first_pass_round,
    )
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        **{k: v for k, v in asdict(run).items() if k != "rounds"},
        "rounds": [asdict(r) for r in rounds],
    }, indent=2))
    return run


# ---------- demo runner ----------

def main():
    """Run the agent on each (prompt, model) cell, quantum half only.
    Report per-round uplift."""
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default="openrouter",
                   choices=list(AGENT_PANELS.keys()),
                   help="Which model panel the agent runs against.")
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    load_env()
    clients = build_clients()
    panel = AGENT_PANELS[args.provider]
    if not panel:
        print(f"No models registered for panel '{args.provider}'.")
        sys.exit(1)
    # Resolve provider key for the client
    provider_key = panel[0].provider  # all entries share provider
    if provider_key not in clients:
        print(f"No client configured for provider '{provider_key}'. Set the appropriate API key in .env.")
        sys.exit(1)
    client = clients[provider_key]

    prompts = {
        json.loads(p.read_text())["id"]: json.loads(p.read_text())
        for p in PROMPTS_DIR.glob("*.json")
    }
    print(f"Agent panel: {args.provider} ({len(panel)} models)")
    print(f"Running agent over {len(prompts)} prompts × {len(panel)} models = "
          f"{len(prompts) * len(panel)} cells, max {args.max_rounds} repair rounds each.\n")

    rows = []
    for pid in sorted(prompts.keys()):
        for model in panel:
            try:
                run = run_agent_one(prompts, pid, "quantum", model,
                                    client, seed=args.seed,
                                    max_rounds=args.max_rounds)
            except Exception as e:
                print(f"  {pid:30s} {model.display_name:24s}  CRASHED: {e}")
                continue
            r0_pass = run.rounds[0].passed if run.rounds else False
            final = run.final_pass
            print(f"  {pid:30s} {model.display_name:24s}  "
                  f"round-0={'P' if r0_pass else 'F'}  "
                  f"final={'P' if final else 'F'}  "
                  f"first_pass_round={run.first_pass_round}  "
                  f"({len(run.rounds)} rounds)")
            rows.append({
                "prompt_id": pid, "model": model.display_name,
                "round_0_pass": r0_pass, "final_pass": final,
                "first_pass_round": run.first_pass_round,
                "n_rounds": len(run.rounds),
            })

    # Aggregate uplift
    print("\n" + "=" * 70)
    print("AGENT UPLIFT SUMMARY")
    print("=" * 70)
    n = len(rows)
    r0_pass = sum(1 for r in rows if r["round_0_pass"])
    final_pass = sum(1 for r in rows if r["final_pass"])
    recovered = sum(1 for r in rows if r["final_pass"] and not r["round_0_pass"])
    print(f"Total cells: {n}")
    print(f"  Round 0 (single-shot) passes: {r0_pass}/{n} = {r0_pass/n*100:.1f}%")
    print(f"  Final passes (after up to 3 repairs): {final_pass}/{n} = {final_pass/n*100:.1f}%")
    print(f"  Cells recovered by feedback (failed round 0, passed eventually): {recovered}")

    # Per-round-of-first-pass distribution (among those that eventually pass)
    from collections import Counter
    rounds_dist = Counter(r["first_pass_round"] for r in rows if r["final_pass"])
    print("\nDistribution of first-pass round (among those that eventually pass):")
    for k in sorted(rounds_dist.keys(), key=lambda x: (x is None, x)):
        print(f"  round {k}: {rounds_dist[k]} cells")

    # Persist summary
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    (AGENT_DIR / "_summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
