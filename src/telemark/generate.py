from __future__ import annotations
import os
from typing import Callable


# Prompt templates per signal type
PROMPTS: dict[str, str] = {
    "password": (
        "Generate a realistic password that someone might use for a personal account. "
        "Output only the password itself, no explanation, no quotes."
    ),
    "log_line": (
        "Generate a realistic Linux system log message (like you'd see in /var/log/syslog). "
        "Output only the log message text (no timestamp prefix), no explanation."
    ),
    "commit_message": (
        "Generate a realistic git commit message summary line (under 72 characters) "
        "for a software project. Output only the commit message, no explanation."
    ),
}


def _openai_generate(prompt: str, model: str, n: int, api_key: str) -> list[str]:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    results = []
    for _ in range(n):
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=1.0,
            max_tokens=100,
        )
        results.append(resp.choices[0].message.content.strip())
    return results


def _anthropic_generate(prompt: str, model: str, n: int, api_key: str) -> list[str]:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    results = []
    for _ in range(n):
        msg = client.messages.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}],
        )
        results.append(msg.content[0].text.strip())
    return results


def _ollama_generate(prompt: str, model: str, n: int) -> list[str]:
    import requests
    results = []
    for _ in range(n):
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=60,
        )
        resp.raise_for_status()
        results.append(resp.json()["response"].strip())
    return results


def generate_samples(
    signal_type: str,
    provider: str,
    model: str,
    n: int = 100,
    custom_prompt: str | None = None,
) -> list[str]:
    """Generate n LLM samples for a signal type from a given provider/model."""
    prompt = custom_prompt or PROMPTS.get(signal_type)
    if not prompt:
        raise ValueError(f"No default prompt for signal_type={signal_type!r}. Pass custom_prompt.")

    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        return _openai_generate(prompt, model, n, key)
    elif provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        return _anthropic_generate(prompt, model, n, key)
    elif provider == "ollama":
        return _ollama_generate(prompt, model, n)
    else:
        raise ValueError(f"Unknown provider: {provider!r}. Use openai, anthropic, or ollama.")
