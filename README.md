![SCR-ISA — Self-Reflective Contextual Reasoning for Implicit Sentiment Analysis](docs/assets/scr-banner.png)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Task: Implicit Sentiment Analysis](https://img.shields.io/badge/Task-Implicit%20Sentiment%20Analysis-087E8B)](#-method)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-B96422)](https://github.com/ngmhoang62/SCR-ISA/blob/main/LICENSE)

SCR predicts **positive**, **negative**, or **neutral** sentiment toward a given aspect of a Laptop or Restaurant review. It combines domain reflection, retrieved examples, and domain-specific reasoning in one inference call per sample. [Read the manuscript](<docs/(SCR) Self-Reflective Contextual Reasoning A Single-Turn Prompting Strategy for Implicit Sentiment Analysis.pdf>).

## 🧩 Method

![SCR workflow from the manuscript. Prepare a review–aspect pair, construct a composite prompt, query the model once, and validate its sentiment label.](docs/assets/scr-workflow.png)

SCR takes a review and a target aspect, such as the example "The steak melted in my mouth" paired with **steak**. A composite prompt gives the model the context it needs to infer a positive evaluation of the steak.

- **Self-reflective contextual prompting.** The model generates domain guidance once per run from a five-pillar reflection prompt. The same guidance is reused for every review.
- **Dynamic few-shot retrieval.** SCR maps the target aspect to a broader category and retrieves up to three annotated examples from that category. It ranks them by cosine similarity between the embeddings of the review-aspect pairs.
- **Domain-adaptive reasoning.** The Laptop and Restaurant prompts guide the model to isolate the target aspect, detect explicit and implicit cues, interpret them in context, assess confidence, and choose a sentiment.
- **Structured output and validation.** One inference call returns a JSON prediction with evidence and confidence. A deterministic check normalizes the label and applies a fallback when needed.

| Benchmark | Explicit (ESA) | Implicit (ISA) |
| --- | ---: | ---: |
| Laptop | 463 | 175 |
| Restaurant | 853 | 267 |

Metrics report three-class Macro-F1 for each subset. Conflict-labeled aspects are excluded. [Data details](data/README.md) · [Prompts](prompts/) · [Configuration](configs/default_config.yaml)

## 🚀 Quick start

### Repository layout

```text
SCR/
|-- main.py                  # Run SCR, zero-shot, or few-shot inference
|-- requirements.txt
|-- configs/
|   `-- default_config.yaml  # Model and experiment settings
|-- data/
|   |-- inputs/              # Benchmark XML and test CSVs
|   `-- few_shot/            # Laptop and Restaurant exemplar pools
|-- prompts/
|   |-- laptops/
|   `-- restaurants/
|-- src/
|   |-- core/                # Retrieval and sentiment validation
|   |-- evaluation/          # ESA and ISA metrics
|   `-- llm/                 # Reflection, prompt building, and API calls
|-- scripts/                 # Data preparation and statistics
|-- tests/
`-- docs/                    # Manuscript, figure, and README assets
```

Use Python 3.10 or later in a virtual environment. Copy [`.env.example`](.env.example) to `.env` and enter credentials for the model you want to run.

```sh
python -m pip install -r requirements.txt
```

| Models | Settings in `.env` |
| --- | --- |
| `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo` | `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_BASE_URL`. Pass `--deployment` if your Azure deployment uses a different name. |
| `gemma-3-4b-it` | `GOOGLE_API_KEY` for the Gemini API. The implementation uses the manuscript's [`google-generativeai` SDK](https://github.com/google-gemini/deprecated-generative-ai-python). |

```sh
# Try SCR on three Laptop ISA samples
python main.py --domain laptop --model gpt-4o --subset isa --limit 3

# Run SCR on both Restaurant subsets with Gemma
python main.py --domain restaurant --model gemma-3-4b-it

# Run the general prompting baselines
python main.py --domain laptop --model gpt-4o --method zero-shot --subset isa
python main.py --domain laptop --model gpt-4o --method few-shot --subset isa
```

### 🧪 Experiment options

| Option | Use |
| --- | --- |
| `--subset all`, `esa`, or `isa` | Select the evaluation split. The default is `all`. |
| `--no-reflection`, `--no-retrieval`, `--no-reasoning`, `--no-validation` | Disable one SCR component for an ablation. |
| `--reflection-scope single` | Use only the first reflection pillar. Set `reflection_max_tokens: null` in a custom YAML and pass it with `--config` to remove the explicit cap. |
| `--reuse-reflection path/to/reflection.txt` | Reuse a reflection across runs. |
| `--output-dir path/to/new-run` | Choose where to save predictions, metrics, settings, and reflection. The default is under `data/outputs/`. |

The first SCR run with retrieval may download `all-MiniLM-L6-v2`.

Run local tests with `python -m pytest -q`. To score saved predictions, use `python -m src.evaluation.evaluator path/to/predictions.csv`.

### 📖 Reading the manuscript

Section 3 describes prompt construction and validation. Section 4 documents the benchmark setup and hyperparameters. Section 5 reports the benchmark results, run-to-run stability, component ablations, and token and latency comparisons. Appendix A contains the Laptop and Restaurant prompt templates.
