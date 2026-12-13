"""Generate domain-level context once before sample-level inference."""

from pathlib import Path


def generate_reflection(provider, prompt_dir, config, scope="five"):
    prompt = (prompt_dir / "self_reflection.txt").read_text(encoding="utf-8").strip()
    if scope == "single":
        prompt = prompt.split("\n2.", 1)[0].rstrip()
    response = provider.generate(
        [{"role": "user", "content": prompt}],
        temperature=config["reflection_temperature"],
        max_tokens=config["reflection_max_tokens"],
    )
    return response.text
