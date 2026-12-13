"""Aspect-constrained semantic retrieval for SCR (Section 3.2.2)."""

import json
from pathlib import Path

import numpy as np


class ExemplarRetriever:
    def __init__(self, domain, embedding_model, top_k):
        from sentence_transformers import SentenceTransformer

        self.domain = domain
        self.examples = load_examples(domain)
        self.top_k = top_k
        self.encoder = SentenceTransformer(embedding_model)
        self.embeddings = {
            category: self.encoder.encode(
                [f"{row['text']} {row['target']}" for row in rows],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for category, rows in self.examples.items()
        }

    def retrieve_batch(self, rows):
        queries = [f"{row['text']} {row['aspect_term']}" for row in rows]
        vectors = self.encoder.encode(queries, normalize_embeddings=True, show_progress_bar=False)
        results = []
        for row, vector in zip(rows, vectors):
            category = self.category(row["aspect_term"])
            cosine = self.embeddings[category] @ vector
            ranks = np.argsort(-cosine, kind="stable")[:self.top_k]
            results.append([self.examples[category][index] for index in ranks])
        return results

    def category(self, target):
        target = target.lower()
        for category, keywords in self.domain["aspect_categories"].items():
            if any(keyword in target for keyword in keywords):
                return category
        return self.domain["default_category"]


def load_examples(domain):
    return json.loads(Path(domain["examples"]).read_text(encoding="utf-8"))
