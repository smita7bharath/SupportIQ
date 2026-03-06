from __future__ import annotations

import asyncio
import json
from typing import Any

from openai import OpenAI


class OpenAIClient:
    def __init__(self, api_key: str, model: str):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    async def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        def _call() -> str:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return response.choices[0].message.content or ""

        return await asyncio.to_thread(_call)

    async def judge_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        text = await self.chat(
            system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.0
        )
        try:
            return json.loads(text)
        except Exception:
            return None
