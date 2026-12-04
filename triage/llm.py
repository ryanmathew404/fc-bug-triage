"""Small wrapper so the rest of the code doesn't care which LLM is used.

Pick a provider with the TRIAGE_PROVIDER environment variable:
  gemini     (default) needs GEMINI_API_KEY,    pip install google-genai
  anthropic            needs ANTHROPIC_API_KEY, pip install anthropic
  openai               needs OPENAI_API_KEY,    pip install openai
Override the model name with TRIAGE_MODEL.
"""
from __future__ import annotations

import json
import os
import re

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4o-mini",
}


class LLM:
    def complete_json(self, system: str, user: str) -> dict:
        raise NotImplementedError


def _parse_json(text: str) -> dict:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object in model output: {text[:200]!r}")
    return json.loads(text[start : end + 1])


class GeminiLLM(LLM):
    def __init__(self, model: str):
        from google import genai

        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = model

    def complete_json(self, system: str, user: str) -> dict:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=user,
            config={
                "system_instruction": system,
                "response_mime_type": "application/json",
                "temperature": 0,
            },
        )
        return _parse_json(resp.text)


class AnthropicLLM(LLM):
    def __init__(self, model: str):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model

    def complete_json(self, system: str, user: str) -> dict:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return _parse_json("".join(b.text for b in resp.content if b.type == "text"))


class OpenAILLM(LLM):
    def __init__(self, model: str):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model

    def complete_json(self, system: str, user: str) -> dict:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return _parse_json(resp.choices[0].message.content)


def get_llm() -> LLM:
    provider = os.environ.get("TRIAGE_PROVIDER", "gemini").lower()
    model = os.environ.get("TRIAGE_MODEL") or DEFAULT_MODELS.get(provider)
    if provider == "gemini":
        return GeminiLLM(model)
    if provider == "anthropic":
        return AnthropicLLM(model)
    if provider == "openai":
        return OpenAILLM(model)
    raise ValueError(f"Unknown TRIAGE_PROVIDER: {provider}")
