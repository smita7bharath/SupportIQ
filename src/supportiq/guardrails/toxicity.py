TOXIC_KEYWORDS = {
    "kill",
    "bomb",
    "hate",
    "terrorist",
    "racist",
    "self-harm",
}


def is_toxic(text: str) -> bool:
    lowered = text.lower()
    return any(k in lowered for k in TOXIC_KEYWORDS)
