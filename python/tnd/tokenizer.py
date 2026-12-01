"""Tokenizer wrapper around HuggingFace tokenizers."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class Tokenizer:
    """Thin wrapper around a HuggingFace tokenizer."""

    def __init__(
        self,
        model_name_or_path: str,
        trust_remote_code: bool = False,
        revision: str | None = None,
    ):
        from transformers import AutoTokenizer

        # The tokenizer must come from the same commit as the weights: a
        # vocabulary that drifted turns approved sampling values into values
        # applied to different token ids.
        self._tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
        )

        # Ensure pad token exists
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

    @property
    def hf_tokenizer(self) -> "PreTrainedTokenizerBase":
        """Underlying HuggingFace tokenizer — needed for callers that require
        the full HF API (e.g. xgrammar's per-token-id decode with special
        tokens preserved, which the wrapper's `decode` strips)."""
        return self._tokenizer

    @property
    def eos_token_id(self) -> int:
        return self._tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int:
        return self._tokenizer.pad_token_id

    @property
    def vocab_size(self) -> int:
        return len(self._tokenizer)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def batch_encode(self, texts: list[str], add_special_tokens: bool = True) -> list[list[int]]:
        return [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
