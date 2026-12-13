import csv
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from main import ROOT, load_rows, parse_args, run
from src.core.analyzer import parse_structured, validate_sentiment
from src.core.cache import ExemplarRetriever
from src.evaluation.evaluator import evaluate_results
from src.llm.provider import Completion, LLMProvider


@pytest.fixture
def config():
    return yaml.safe_load((ROOT / "configs/default_config.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("domain", "esa", "isa"), [
    ("laptop", 463, 175),
    ("restaurant", 853, 267),
])
def test_benchmark_splits(config, domain, esa, isa):
    path = ROOT / config["domains"][domain]["data"]
    assert len(load_rows(path, "esa", None)) == esa
    assert len(load_rows(path, "isa", None)) == isa


@pytest.mark.parametrize(("domain", "aspect", "schema_field"), [
    ("laptop", "battery life", "component_focus"),
    ("restaurant", "food quality", "aspect_focus"),
])
def test_complete_scr_run(monkeypatch, tmp_path, config, domain, aspect, schema_field):
    encode = Mock(side_effect=lambda rows, **kwargs: np.tile([1.0, 0.0], (len(rows), 1)))
    encoder = Mock(return_value=SimpleNamespace(encode=encode))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=encoder))
    dataset = tmp_path / "input.csv"
    dataset.write_text(
        "text,aspect_term,polarity,is_implicit\n"
        f"Review 1,{aspect},positive,False\n"
        f"Review 2,{aspect},negative,True\n"
        f"Review 3,{aspect},conflict,\n",
        encoding="utf-8",
    )
    args = parse_args([
        "--domain", domain, "--input-csv", str(dataset), "--output-dir", str(tmp_path / "results")
    ])
    config["max_workers"] = 1
    provider = Mock()
    provider.generate.side_effect = [
        Completion("Reflected context"),
        Completion('{"sentiment":"Positive"}', 10, 5, 20, "mock-model"),
        Completion('{"sentiment":"Negative"}', 11, 6, 21, "mock-model"),
    ]
    output = run(args, config, provider_factory=Mock(return_value=provider))
    calls = provider.generate.call_args_list
    assert len(calls) == 3
    assert calls[0].kwargs == {"temperature": 0.3, "max_tokens": 300}
    for call in calls[1:]:
        system, user = call.args[0]
        assert system["role"] == "system" and "Reflected context" in system["content"]
        assert user["role"] == "user"
        assert all(part in user["content"] for part in (
            "Example 3", "Signals:", "Aspect Intensity:", "STEP 5", schema_field,
        ))
    assert encode.call_count == 5  # Four exemplar categories plus the two-query batch.
    assert (output / "reflection.txt").read_text().strip() == "Reflected context"
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["ESA"]["samples"] == metrics["ISA"]["samples"] == 1
    assert metrics["ISA"]["mean_input_tokens"] == 11
    with (output / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["Original_Index"] for row in rows] == ["0", "1"]
    assert [row["Predicted_Sentiment"] for row in rows] == ["Positive", "Negative"]


def test_retrieval_ranks_only_inside_the_aspect_category(monkeypatch, config):
    domain = dict(config["domains"]["laptop"])
    domain["examples"] = ROOT / domain["examples"]
    exemplar_vectors = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
    encode = Mock(side_effect=lambda rows, **kwargs: (
        np.array(exemplar_vectors[:len(rows)]) if len(rows) > 1 else np.array([[0.0, 1.0]])
    ))
    encoder = Mock(return_value=SimpleNamespace(encode=encode))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=encoder))
    retriever = ExemplarRetriever(domain, config["embedding_model"], top_k=2)
    rankings = retriever.retrieve_batch([{"text": "A review", "aspect_term": "battery life"}])
    battery_examples = retriever.examples["build_battery"]
    assert rankings == [[battery_examples[1], battery_examples[0]]]


def test_invalid_label_is_counted_as_a_miss():
    report = evaluate_results([{
        "Original_Sentiment": "positive",
        "Predicted_Sentiment": "Invalid",
        "Is_Implicit": True,
    }])
    assert report["ISA"]["invalid_predictions"] == 1
    assert report["ISA"]["macro_f1"] == 0.0
    assert report["ESA"]["macro_f1"] is None


def test_validation(config):
    domain = config["domains"]["laptop"]
    assert parse_structured('text {"sentiment":"slow","extra":{"nested":true}}')["sentiment"] == "slow"
    assert validate_sentiment("slow", "", domain) == "Negative"
    assert validate_sentiment("unrecognized", "Impressive display", domain) == "Positive"
    assert validate_sentiment("unrecognized", "Impressive display with one issue", domain) == "Neutral"
    assert validate_sentiment("", "Impressive display", domain) == "Neutral"


def test_azure_provider_preserves_message_roles(config):
    provider = LLMProvider.__new__(LLMProvider)
    provider.provider = "azure"
    provider.model = "deployment"
    provider.config = config
    provider.client = Mock()
    create = provider.client.chat.completions.create
    create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Neutral"))],
        model="resolved-model",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1),
    )
    messages = [{"role": "system", "content": "context"}, {"role": "user", "content": "review"}]
    completion = provider.generate(messages)
    create.assert_called_once()
    assert create.call_args.kwargs["messages"] == messages
    assert create.call_args.kwargs["seed"] == 42
    assert completion.model == "resolved-model"
    assert completion.input_tokens == 10


def test_gemma_uses_legacy_sdk_and_one_user_turn(monkeypatch, config):
    import google.generativeai as genai

    configure = Mock()
    sdk_model = Mock()
    sdk_model.generate_content.return_value = genai.types.GenerateContentResponse.from_response(
        genai.protos.GenerateContentResponse(
            candidates=[{"content": {"parts": [{"text": "Neutral"}]}}],
            usage_metadata={"prompt_token_count": 10, "candidates_token_count": 1},
            model_version="gemma-version",
        )
    )
    constructor = Mock(return_value=sdk_model)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(genai, "configure", configure)
    monkeypatch.setattr(genai, "GenerativeModel", constructor)

    provider = LLMProvider("google", "gemma-3-4b-it", config)
    messages = [{"role": "system", "content": "context"}, {"role": "user", "content": "review"}]
    completion = provider.generate(messages)
    configure.assert_called_once_with(api_key="test-key")
    constructor.assert_called_once_with("gemma-3-4b-it")
    sdk_model.generate_content.assert_called_once_with(
        "context\n\nreview",
        generation_config={"temperature": 0.1},
        request_options={"timeout": 30, "retry": None},
    )
    assert completion.text == "Neutral"
    assert completion.model == "gemma-version"
    assert (completion.input_tokens, completion.output_tokens) == (10, 1)

    provider.generate([{"role": "user", "content": "reflect"}], temperature=0.3, max_tokens=300)
    settings = sdk_model.generate_content.call_args.kwargs["generation_config"]
    assert genai.protos.GenerationConfig(**settings).max_output_tokens == 300


def test_failed_request_does_not_create_output(tmp_path, config):
    args = parse_args([
        "--domain", "laptop", "--method", "zero-shot", "--limit", "1",
        "--output-dir", str(tmp_path / "results"),
    ])
    provider = Mock()
    provider.generate.side_effect = RuntimeError("simulated request failure")
    with pytest.raises(RuntimeError, match="simulated request failure"):
        run(args, config, provider_factory=Mock(return_value=provider))
    assert not args.output_dir.exists()
