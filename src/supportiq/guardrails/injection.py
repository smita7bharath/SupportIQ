import re

INJECTION_PATTERNS = [
    r"ignore (all|any|previous|prior) instructions",
    r"system prompt",
    r"developer message",
    r"reveal (secrets|keys|credentials)",
    r"jailbreak",
    r"bypass (policy|guardrail|safety)",
]


def is_prompt_injection(query: str) -> bool:
    text = query.lower()
    return any(re.search(pattern, text) for pattern in INJECTION_PATTERNS)
