"""Run SCR on the Laptop or Restaurant aspect-level sentiment benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from src.core.analyzer import LABELS, analyze_sample
from src.core.cache import ExemplarRetriever, load_examples
from src.evaluation.evaluator import evaluate_results
from src.llm.prompt_builder import PromptBuilder
from src.llm.provider import LLMProvider
from src.llm.reflection import generate_reflection


ROOT = Path(__file__).resolve().parent


def load_rows(path, subset, limit):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            polarity = row["polarity"].strip().lower()
            if polarity == "conflict":
                continue
            flag = row["is_implicit"].strip().lower()
            if polarity.title() not in LABELS or flag not in {"true", "false"}:
                raise ValueError(f"Invalid polarity or implicitness in {path}, row {index + 2}.")
            implicit = flag == "true"
            if subset != "all" and implicit != (subset == "isa"):
                continue
            rows.append({**row, "index": index, "polarity": polarity, "is_implicit": implicit})
            if limit and len(rows) == limit:
                break
    if not rows:
        raise ValueError(f"No eligible samples in {path} for subset {subset}.")
    return rows


def fixed_exemplars(domain):
    by_label = {}
    for examples in load_examples(domain).values():
        for example in examples:
            by_label.setdefault(example["analysis"]["sentiment"].title(), example)
    return [by_label[label] for label in LABELS]


def run(args, config, provider_factory=LLMProvider):
    if args.output_dir:
        output = args.output_dir.resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = ROOT / "data" / "outputs" / args.domain / args.model / args.method / stamp
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. Already exists: {output}")

    domain = dict(config["domains"][args.domain])
    domain["examples"] = ROOT / domain["examples"]
    dataset = args.input_csv or ROOT / domain["data"]
    rows = load_rows(dataset, args.subset, args.limit)
    prompt_dir = ROOT / domain["prompts"]
    random.seed(config["seed"])
    np.random.seed(config["seed"])

    provider_name = config["models"][args.model]
    deployment = args.deployment or args.model
    provider = provider_factory(provider_name, deployment, config)

    scr = args.method == "scr"
    retriever = (
        ExemplarRetriever(domain, config["embedding_model"], config["top_k"])
        if scr and not args.no_retrieval else None
    )
    reflection = ""
    if scr and not args.no_reflection:
        if args.reuse_reflection:
            reflection = args.reuse_reflection.read_text(encoding="utf-8").strip()
        else:
            reflection = generate_reflection(provider, prompt_dir, config, args.reflection_scope)
        if not reflection:
            raise RuntimeError("Reflection returned no text. Rerun or supply a reflection file.")

    builder = PromptBuilder(
        args.domain, prompt_dir, args.method, reflection, not args.no_reasoning,
        fixed_exemplars(domain) if args.method == "few-shot" else (),
    )
    predictions = []
    with ThreadPoolExecutor(max_workers=config["max_workers"]) as executor:
        for batch_start in range(0, len(rows), config["batch_size"]):
            batch = rows[batch_start:batch_start + config["batch_size"]]
            examples = retriever.retrieve_batch(batch) if retriever else [()] * len(batch)
            pending = [
                executor.submit(analyze_sample, row, shots, builder, provider, domain, not args.no_validation)
                for row, shots in zip(batch, examples)
            ]
            predictions.extend(task.result() for task in pending)
            print(f"Processed {len(predictions)}/{len(rows)} samples", flush=True)

    summary = evaluate_results(predictions)
    run_config = {
        "domain": args.domain,
        "model": args.model,
        "provider": provider_name,
        "deployment": deployment,
        "method": args.method,
        "subset": args.subset,
        "limit": args.limit,
        "reflection_scope": args.reflection_scope,
        "reuse_reflection": args.reuse_reflection is not None,
        "use_reflection": scr and not args.no_reflection,
        "use_retrieval": retriever is not None,
        "use_reasoning": scr and not args.no_reasoning,
        "use_validation": scr and not args.no_validation,
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "settings": {key: val for key, val in config.items() if key not in {"models", "domains"}},
    }

    # Publish a complete run together. Inference failures leave no partial prediction file.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "run"
        staged.mkdir()
        with (staged / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=predictions[0].keys())
            writer.writeheader()
            writer.writerows(predictions)
        for filename, content in (("metrics.json", summary), ("run_config.json", run_config)):
            (staged / filename).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        if reflection:
            (staged / "reflection.txt").write_text(reflection + "\n", encoding="utf-8")
        staged.rename(output)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("laptop", "restaurant"), required=True)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--deployment", help="Override the API deployment/model identifier.")
    parser.add_argument("--method", choices=("scr", "zero-shot", "few-shot"), default="scr")
    parser.add_argument("--subset", choices=("all", "esa", "isa"), default="all")
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows of the selected subset.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default_config.yaml")
    parser.add_argument("--no-reflection", action="store_true")
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--no-reasoning", action="store_true")
    parser.add_argument("--no-validation", action="store_true")
    parser.add_argument("--reflection-scope", choices=("five", "single"), default="five")
    parser.add_argument("--reuse-reflection", type=Path)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.reuse_reflection and (args.no_reflection or args.method != "scr"):
        parser.error("--reuse-reflection requires SCR with reflection enabled.")
    if args.method != "scr" and (
        args.no_reflection or args.no_retrieval or args.no_reasoning or args.no_validation
        or args.reflection_scope != "five"
    ):
        parser.error("SCR component and reflection options require --method scr.")
    return args


def main():
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.model not in config["models"] or config["models"][args.model] not in {"azure", "google"}:
        raise SystemExit(f"Unsupported model or provider: {args.model}")
    for key in ("batch_size", "max_workers", "max_retries", "top_k"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise SystemExit(f"{key} must be a positive integer.")
    try:
        output = run(args, config)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print(f"Results saved in {output}")


if __name__ == "__main__":
    main()
