"""Prompt composition for SCR and the general prompting baselines."""

from pathlib import Path


class PromptBuilder:
    def __init__(self, domain, prompt_dir, method, reflection="", use_reasoning=True, fixed_examples=()):
        self.domain = domain
        self.method = method
        self.fixed_examples = fixed_examples
        prompt_dir = Path(prompt_dir)
        if method == "scr":
            self.system = (prompt_dir / "base_system.txt").read_text(encoding="utf-8").strip()
            if reflection:
                self.system += f"\n\nEXPERT INSIGHTS:\n{reflection}"
            self.reasoning = (
                (prompt_dir / "analysis_framework.txt").read_text(encoding="utf-8").strip()
                if use_reasoning else ""
            )
            self.output = (prompt_dir / "output_format.txt").read_text(encoding="utf-8").strip()

    def messages(self, text, target, examples=()):
        if self.method == "scr":
            target_description = "component" if self.domain == "laptop" else "aspect"
            sections = [
                f'Analyze the sentiment in this {self.domain} review regarding the specific '
                f'{target_description}: "{target}"',
                f'{self.domain.upper()} REVIEW:\n"{text}"',
            ]
            if examples:
                sections.append(
                    f"RELEVANT {self.domain.upper()} EXAMPLES:\n\n" +
                    "\n\n".join(self.enriched_example(i, row) for i, row in enumerate(examples, 1))
                )
            if self.reasoning:
                sections.append(self.reasoning.replace("{aspect}", target))
            sections.append(self.output.replace("{aspect}", target))
            return [
                {"role": "system", "content": self.system},
                {"role": "user", "content": "\n\n".join(sections)},
            ]

        user = (
            f"Determine the sentiment expressed toward the specified aspect in the {self.domain} review. "
            "Return exactly one label: Positive, Negative, or Neutral."
        )
        for index, row in enumerate(self.fixed_examples, 1):
            user += (
                f'\n\nExample {index}:\nText: "{row["text"]}"\nTarget: "{row["target"]}"'
                f'\nSentiment: {row["analysis"]["sentiment"]}'
            )
        user += f'\n\nText: "{text}"\nTarget: "{target}"\nSentiment:'
        return [
            {"role": "system", "content": "You are an expert in aspect-based sentiment analysis."},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def enriched_example(index, row):
        analysis = row["analysis"]
        intensity = analysis.get("aspect_intensity", analysis.get("tech_intensity"))
        tone = analysis.get("evaluation_tone", analysis.get("emotional_tone"))
        return (
            f'Example {index} - Aspect: {row["target"]}\n'
            f'Review: "{row["text"]}"\n'
            f'Analysis: {analysis["sentiment"]} (Confidence: {analysis["confidence"]}%)\n'
            f'Signals: {", ".join(analysis["signals"])}\n'
            f'Key Insight: {analysis["reason"]}\n'
            f'Aspect Intensity: {intensity}\nEvaluation Tone: {tone}'
        )
