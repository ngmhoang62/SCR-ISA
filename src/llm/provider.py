"""LLM transport for Azure OpenAI and the legacy Google Generative AI SDK."""

from dataclasses import dataclass
import os
from time import perf_counter, sleep


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0
    model: str | None = None


class LLMProvider:
    def __init__(self, provider, model, config):
        from dotenv import load_dotenv

        load_dotenv()
        self.provider = provider
        self.model = model
        self.config = config

        if provider == "google":
            import google.generativeai as genai

            key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if not key:
                raise ValueError("Set GOOGLE_API_KEY in .env for Gemma.")
            genai.configure(api_key=key)
            self.client = genai.GenerativeModel(model)
        elif provider == "azure":
            from openai import OpenAI

            base_url = os.environ.get("AZURE_OPENAI_BASE_URL")
            key = os.environ.get("AZURE_OPENAI_API_KEY")
            if not base_url or not key:
                raise ValueError("Set AZURE_OPENAI_BASE_URL and AZURE_OPENAI_API_KEY in .env.")
            self.client = OpenAI(
                base_url=base_url,
                api_key=key,
                timeout=config["timeout_seconds"],
                max_retries=config["max_retries"] - 1,
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def generate(self, messages, *, temperature=None, max_tokens=None):
        temperature = self.config["temperature"] if temperature is None else temperature
        if self.provider == "google":
            return self._generate_gemma(messages, temperature, max_tokens)

        options = {"max_tokens": max_tokens} if max_tokens is not None else {}
        started = perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            seed=self.config["seed"],
            **options,
        )
        latency_ms = (perf_counter() - started) * 1000
        return Completion(
            text=(response.choices[0].message.content or "").strip(),
            input_tokens=getattr(response.usage, "prompt_tokens", None),
            output_tokens=getattr(response.usage, "completion_tokens", None),
            latency_ms=latency_ms,
            model=response.model,
        )

    def _generate_gemma(self, messages, temperature, max_tokens):
        from google.api_core.retry import if_transient_error

        # Gemma receives the system context and task as one user turn (Section 4.6.1).
        prompt = "\n\n".join(message["content"] for message in messages)
        # The released google-generativeai 0.8.5 request schema has no seed field.
        generation = {"temperature": temperature}
        if max_tokens is not None:
            generation["max_output_tokens"] = max_tokens
        request = {"timeout": self.config["timeout_seconds"], "retry": None}

        started = perf_counter()
        attempts = self.config["max_retries"]
        for attempt in range(1, attempts + 1):
            try:
                response = self.client.generate_content(
                    prompt,
                    generation_config=generation,
                    request_options=request,
                )
                break
            except Exception as error:
                if attempt == attempts or not if_transient_error(error):
                    raise
                sleep(2 ** (attempt - 1))

        latency_ms = (perf_counter() - started) * 1000
        try:
            text = response.text.strip()
        except ValueError:
            # The SDK has no text accessor value for blocked or empty responses.
            text = ""
        usage = getattr(response, "usage_metadata", None)
        return Completion(
            text=text,
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            latency_ms=latency_ms,
            model=getattr(response, "model_version", None) or self.model,
        )
