from __future__ import annotations

import json
from typing import Any

import httpx


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout_seconds: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def chat(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str | None:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                return resp.json().get("message", {}).get("content", "")
        except Exception:
            return None

    async def judge_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        text = await self.chat(
            system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.0
        )
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            return None
