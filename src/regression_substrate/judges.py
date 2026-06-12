"""
judges.py — ready-to-use judges so a new project doesn't have to write scoring
from scratch. The hard part of adopting the gate is producing scores; this gives
you a working LLM-as-judge in two lines.

    from regression_substrate import LLMJudge, Judge
    judge_fn = LLMJudge.from_openai(openai_client)        # or .from_anthropic(...)
    score = judge_fn("How do I reset?", "Click the reset link we email you.")
    # calibrate it like any judge:
    cal = Judge(judge_fn).calibrate(gold_records)

LLMJudge is provider-agnostic: at its core it wraps any `complete(prompt) -> str`
callable, so it works with OpenAI, Anthropic, Groq, a local model, anything. The
.from_openai / .from_anthropic helpers target current SDKs; if your SDK version
differs, pass your own `complete` callable instead. Use temperature 0 so scores
are stable across replays.
"""

from __future__ import annotations
import re


class LLMJudge:
    DEFAULT_RUBRIC = (
        "You are grading how well an assistant answered a user's question.\n"
        "Consider accuracy, completeness, and helpfulness.\n"
        "Respond with ONLY a single number from 0.0 (useless or wrong) to "
        "1.0 (excellent). No words.\n\n"
        "Question: {question}\n"
        "Answer: {answer}\n"
        "Score:"
    )

    def __init__(self, complete, rubric: str | None = None, name: str = "llm-judge"):
        # complete: callable(prompt: str) -> str
        self.complete = complete
        self.rubric = rubric or self.DEFAULT_RUBRIC
        self.name = name

    def __call__(self, question: str, answer: str) -> float:
        text = self.complete(self.rubric.format(question=question, answer=answer))
        return self._parse(text)

    @staticmethod
    def _parse(text) -> float:
        m = re.search(r"\d+(?:\.\d+)?", str(text))
        if not m:
            raise ValueError(f"LLMJudge: could not parse a score from output: {text!r}")
        val = float(m.group(0))
        if val > 1.0:                       # tolerate 0-5 or 0-100 scales
            val = val / 5.0 if val <= 5.0 else val / 100.0
        return max(0.0, min(1.0, round(val, 3)))

    # --- convenience constructors (target current SDKs; verify your version) ---

    @classmethod
    def from_openai(cls, client, model: str = "gpt-4o-mini", **kw):
        def complete(prompt: str) -> str:
            r = client.chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content
        return cls(complete, **kw)

    @classmethod
    def from_anthropic(cls, client, model: str = "claude-haiku-4-5", **kw):
        def complete(prompt: str) -> str:
            r = client.messages.create(
                model=model, max_tokens=16, temperature=0,
                messages=[{"role": "user", "content": prompt}])
            return r.content[0].text
        return cls(complete, **kw)


if __name__ == "__main__":
    # Mock completion to demonstrate parsing without an API key.
    def mock(prompt):
        return "0.82" if "reset" in prompt.lower() else "2 out of 5"
    j = LLMJudge(mock)
    print("score (0-1 reply):", j("How do I reset?", "Click the reset link."))
    print("score (0-5 reply):", j("Refund?", "no"))
