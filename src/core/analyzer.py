"""Single-turn inference and deterministic sentiment validation."""

import json
import re


LABELS = ("Positive", "Negative", "Neutral")
INVALID_LABEL = "Invalid"


def analyze_sample(row, examples, builder, provider, domain, use_validation=True):
    messages = builder.messages(row["text"], row["aspect_term"], examples)
    response = provider.generate(messages)
    if builder.method == "scr":
        structured = parse_structured(response.text)
        sentiment = structured.get("sentiment")
        if use_validation and sentiment is None and not structured:
            # Recover a label from unstructured replies without using a second model call.
            sentiment = response.text
    else:
        structured = {}
        sentiment = response.text
    if builder.method == "scr" and use_validation:
        label = validate_sentiment(sentiment, row["text"], domain)
    else:
        label = canonical_label(sentiment)
    return {
        "Original_Index": row["index"],
        "Text": row["text"],
        "Target": row["aspect_term"],
        "Original_Sentiment": row["polarity"],
        "Is_Implicit": row["is_implicit"],
        "Predicted_Sentiment": label,
        "Retrieved_Examples": len(examples),
        "Resolved_Model": response.model,
        "Input_Tokens": response.input_tokens,
        "Output_Tokens": response.output_tokens,
        "Inference_Latency_MS": round(response.latency_ms, 2),
        "Structured_Output": json.dumps(structured, ensure_ascii=False),
        "Raw_Output": response.text,
    }


def canonical_label(value):
    label = value.strip().title() if isinstance(value, str) else ""
    return label if label in LABELS else INVALID_LABEL


def parse_structured(raw):
    clean = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.IGNORECASE)
    try:
        result = json.loads(clean)
    except json.JSONDecodeError:
        start = clean.find("{")
        if start < 0:
            return {}
        try:
            result, _ = json.JSONDecoder().raw_decode(clean[start:])
        except json.JSONDecodeError:
            return {}
    return result if isinstance(result, dict) else {}


def validate_sentiment(sentiment, text, domain):
    if not isinstance(sentiment, str) or not sentiment.strip():
        return "Neutral"
    normalized = sentiment.strip().lower()
    for label in LABELS:
        if normalized == label.lower():
            return label
    cues = domain["label_cues"]
    # Exact word matching prevents a short cue such as "poor" matching an unrelated word.
    for label in LABELS:
        candidates = [label.lower(), *cues[label.lower()]]
        if any(re.search(rf"\b{re.escape(cue)}\b", normalized) for cue in candidates):
            return label
    text = text.lower()
    positive = sum(cue in text for cue in domain["review_cues"]["positive"])
    negative = sum(cue in text for cue in domain["review_cues"]["negative"])
    if positive == negative:
        return "Neutral"
    return "Positive" if positive > negative else "Negative"
