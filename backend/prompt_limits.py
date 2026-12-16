"""Validate both native SDXL tokenizers without truncating the supplied text."""


class PromptLimitError(ValueError):
    def __init__(self, counts):
        self.counts = counts
        exceeded = [f"{c['field']} / {c['encoder']}: {c['tokens']}/{c['limit']} tokens"
                    for c in counts if c["tokens"] > c["limit"]]
        super().__init__("SDXL prompt limit exceeded (" + "; ".join(exceeded)
                         + "). No text was truncated. Shorten the prompt before retrying.")


def check_prompt_limits(pipe, prompt: str, negative_prompt=None) -> list[dict]:
    counts = []
    for suffix in ("", "_2"):
        tokenizer = getattr(pipe, "tokenizer" + suffix, None)
        encoder = getattr(pipe, "text_encoder" + suffix, None)
        if tokenizer is None or encoder is None:
            raise ValueError("Both native SDXL tokenizers and text encoders are required")
        limit = min(int(tokenizer.model_max_length), int(encoder.config.max_position_embeddings))
        for field, text in (("prompt", prompt), ("negative_prompt", negative_prompt)):
            if text is None or not text.strip():
                continue
            tokens = tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"]
            counts.append({"field": field, "encoder": "text_encoder" + suffix,
                           "tokens": len(tokens), "limit": limit})
    if any(c["tokens"] > c["limit"] for c in counts):
        raise PromptLimitError(counts)
    return counts
