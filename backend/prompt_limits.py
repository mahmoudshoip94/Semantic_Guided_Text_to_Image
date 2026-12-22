"""Measure the exact native FLUX Qwen3 conditioning input before truncation."""

MAX_SEQUENCE_LENGTH = 512


class PromptLimitError(ValueError):
    def __init__(self, counts):
        self.counts = counts
        count = counts[0]
        super().__init__(f"FLUX prompt limit exceeded ({count['tokens']}/{count['limit']} tokens, "
                         "including chat template). Shorten the prompt before retrying.")


def check_prompt_limits(tokenizer, prompt: str) -> list[dict]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    tokens = tokenizer(text, truncation=False)["input_ids"]
    counts = [{"field": "prompt", "encoder": "Qwen3", "tokens": len(tokens), "limit": MAX_SEQUENCE_LENGTH}]
    if len(tokens) > MAX_SEQUENCE_LENGTH:
        raise PromptLimitError(counts)
    return counts
