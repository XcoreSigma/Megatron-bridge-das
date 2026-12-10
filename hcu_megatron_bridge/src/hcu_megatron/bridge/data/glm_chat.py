# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GLM Chat SFT tokenization, EOS handling, and assistant loss masking.

Upstream Megatron-Bridge ``tokenize_chat_example`` requires either Jinja
``{% generation %}`` blocks in the HF ``chat_template`` or a built-in entry in
``infer_assistant_mask_boundary_config``. None of GLM-4-9B-0414, GLM-4-32B-0414,
or GLM-4.7-Flash include ``{% generation %}`` tags, and GLM chat templates have
two structural properties that differ from ChatML / Llama-3:

1. **Implicit turn termination**: Assistant turns do not emit a dedicated
   ``<|im_end|>`` token; instead, intermediate turns end at the next role token
   (``<|user|>`` or ``<|observation|>``), and ``apply_chat_template(...,
   add_generation_prompt=False)`` omits a trailing EOS token after the final
   assistant turn.
2. **Model-specific assistant prefixes**:
   - GLM-4-9B/32B-0414: ``add_generation_prompt=True`` ends at ``<|assistant|>``
     (without ``\n``), so the leading ``\n`` after ``<|assistant|>`` is part of
     the supervised generation span, and ``eos_token`` is ``<|user|>``.
   - GLM-4.7-Flash: ``add_generation_prompt=True`` ends at ``<|assistant|><think>``
     (or ``<|assistant|></think>`` when ``enable_thinking=False``), where
     ``<think>`` and ``</think>`` are dedicated special tokens and ``eos_token``
     is ``<|endoftext|>``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import wraps
from typing import Any, Literal

import torch

from megatron.bridge.data.conversation_processing import (
    TokenizedConversation,
    _apply_tokenized_chat_template,
    _chat_template_input_ids,
    _get_chat_template,
    _get_explicit_attribute,
    chat_template_kwargs_from_example,
    get_processor_tokenizer,
    normalize_chat_conversation,
)
from megatron.bridge.data.datasets.utils import GENERATION_REGEX


_GLM_ROLE_MARKERS = ("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>")


def is_glm_chat_template(template: str | None) -> bool:
    """Return True when *template* matches the GLM-4 / GLM-4.7 chat format."""
    if not isinstance(template, str):
        return False
    return "[gMASK]<sop>" in template and "<|user|>" in template and "<|assistant|>" in template


def _single_special_token_id(tokenizer: Any, token_str: str) -> int | None:
    """Return the token ID if *token_str* maps to a single added/special token."""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if convert is None:
        return None
    tok_id = convert(token_str)
    if not isinstance(tok_id, int) or tok_id < 0:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None and tok_id == unk_id:
        return None
    # Verify round-trip encoding does not split into multiple subwords
    encode = getattr(tokenizer, "encode", None)
    if encode is not None:
        try:
            encoded = encode(token_str, add_special_tokens=False)
            if encoded != [tok_id]:
                return None
        except Exception:
            return None
    return tok_id


def tokenize_glm_chat_example(
    example_or_conversation: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    processor: Any,
    *,
    tool_schemas: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    max_length: int | None = None,
    skipped_tokens: torch.Tensor | None = None,
    loss_mode: Literal["assistant", "last_turn", "full"] = "assistant",
    return_final_assistant_start: bool = False,
) -> TokenizedConversation:
    """Render, append trailing EOS, and build an exact GLM assistant loss mask."""
    if loss_mode not in {"assistant", "last_turn", "full"}:
        raise ValueError("Chat SFT loss_mode must be assistant, last_turn, or full.")

    conversation = normalize_chat_conversation(example_or_conversation)
    template_kwargs = chat_template_kwargs_from_example(example_or_conversation)
    if not template_kwargs.get("tools") and tool_schemas is not None:
        template_kwargs["tools"] = tool_schemas

    tokenizer = get_processor_tokenizer(processor)
    template_owner = tokenizer if _get_explicit_attribute(tokenizer, "apply_chat_template") is not None else processor
    if template_owner is None or _get_explicit_attribute(template_owner, "apply_chat_template") is None:
        raise ValueError("Chat preprocessing requires a processor or tokenizer with apply_chat_template.")

    tokenize_kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": False,
        "return_dict": True,
        **template_kwargs,
    }
    tokenized_chat = _apply_tokenized_chat_template(template_owner, conversation, tokenize_kwargs)
    ids = list(_chat_template_input_ids(tokenized_chat))

    system_id = _single_special_token_id(tokenizer, "<|system|>")
    user_id = _single_special_token_id(tokenizer, "<|user|>")
    assistant_id = _single_special_token_id(tokenizer, "<|assistant|>")
    observation_id = _single_special_token_id(tokenizer, "<|observation|>")
    eot_id = _single_special_token_id(tokenizer, "<|endoftext|>")
    think_start_id = _single_special_token_id(tokenizer, "<think>")
    think_end_id = _single_special_token_id(tokenizer, "</think>")

    if assistant_id is None or user_id is None:
        raise ValueError("GLM chat tokenizer is missing <|assistant|> or <|user|> special tokens.")

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    if eos_id is None:
        eos_id = eot_id if eot_id is not None else user_id

    stop_token_ids = {tid for tid in (eos_id, user_id, observation_id, eot_id) if tid is not None}
    role_marker_ids = {tid for tid in (system_id, user_id, assistant_id, observation_id) if tid is not None}
    turn_handoff_ids = {tid for tid in (user_id, observation_id, eot_id) if tid is not None}

    # GLM apply_chat_template(..., add_generation_prompt=False) omits trailing EOS.
    # Append eos_token_id when the conversation terminates with an assistant turn so
    # the model is supervised to stop generation cleanly.
    if conversation and conversation[-1].get("role") == "assistant" and eos_id is not None:
        if not ids or ids[-1] not in stop_token_ids:
            ids.append(int(eos_id))

    # Apply max_length truncation consistently with tokenizer.truncation_side.
    if max_length is not None and len(ids) > max_length:
        if getattr(tokenizer, "truncation_side", "right") == "left":
            ids = ids[-max_length:]
        else:
            ids = ids[:max_length]

    input_ids = torch.tensor(ids, dtype=torch.long)

    # Locate all top-level role marker positions.
    role_positions = [idx for idx, tid in enumerate(ids) if tid in role_marker_ids]

    assistant_spans: list[tuple[int, int]] = []
    for marker_idx, pos in enumerate(role_positions):
        if ids[pos] != assistant_id:
            continue
        span_start = pos + 1
        if span_start >= len(ids):
            continue
        # On GLM-4.7-Flash, <think> and </think> are dedicated special tokens emitted
        # directly after <|assistant|> by the template (and by add_generation_prompt=True).
        # Mask that leading thinking-mode header so training aligns with inference prompts.
        if (
            think_start_id is not None
            and think_end_id is not None
            and ids[span_start] in (think_start_id, think_end_id)
        ):
            span_start += 1

        next_pos = role_positions[marker_idx + 1] if marker_idx + 1 < len(role_positions) else len(ids)
        if next_pos < len(ids) and ids[next_pos] in turn_handoff_ids:
            # Include <|user|> / <|observation|> at the end of an assistant turn:
            # predicting this token teaches the model when to stop / hand off.
            span_end = next_pos + 1
        else:
            span_end = next_pos

        if span_start < span_end:
            assistant_spans.append((span_start, span_end))

    if loss_mode == "full":
        assistant_mask = torch.ones(len(ids), dtype=torch.bool)
    else:
        assistant_mask = torch.zeros(len(ids), dtype=torch.bool)
        selected_spans = assistant_spans[-1:] if (loss_mode == "last_turn" and assistant_spans) else assistant_spans
        for span_start, span_end in selected_spans:
            assistant_mask[span_start:span_end] = True

    if skipped_tokens is not None and skipped_tokens.numel() > 0:
        assistant_mask &= ~torch.isin(input_ids, skipped_tokens.to(device=input_ids.device, dtype=torch.long))

    final_assistant_start = None
    if return_final_assistant_start:
        if assistant_spans:
            final_assistant_start = assistant_spans[-1][0]
        else:
            final_assistant_start = len(ids)

    return TokenizedConversation(
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        conversation=conversation,
        final_assistant_start=final_assistant_start,
    )


def tokenize_chat_example_wrapper(orig_fn):
    """Wrap upstream ``tokenize_chat_example`` to support GLM chat templates."""

    @wraps(orig_fn)
    def wrapped(
        example_or_conversation: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        processor: Any,
        *,
        tool_schemas: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        max_length: int | None = None,
        skipped_tokens: torch.Tensor | None = None,
        boundary_config: Any = None,
        warn_on_all_masked: bool = True,
        loss_mode: Literal["assistant", "last_turn", "full"] = "assistant",
        return_final_assistant_start: bool = False,
    ) -> TokenizedConversation:
        if boundary_config is None:
            tokenizer = get_processor_tokenizer(processor)
            template = _get_chat_template(tokenizer, processor)
            if is_glm_chat_template(template) and GENERATION_REGEX.search(template) is None:
                return tokenize_glm_chat_example(
                    example_or_conversation,
                    processor,
                    tool_schemas=tool_schemas,
                    max_length=max_length,
                    skipped_tokens=skipped_tokens,
                    loss_mode=loss_mode,
                    return_final_assistant_start=return_final_assistant_start,
                )
        return orig_fn(
            example_or_conversation,
            processor,
            tool_schemas=tool_schemas,
            max_length=max_length,
            skipped_tokens=skipped_tokens,
            boundary_config=boundary_config,
            warn_on_all_masked=warn_on_all_masked,
            loss_mode=loss_mode,
            return_final_assistant_start=return_final_assistant_start,
        )

    return wrapped


def _local_chat_jsonl_dataset_config(config: Any) -> Any:
    """Build a local chat JSONL (``messages`` / ``conversations``) SFT config."""
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.recipes.utils.dataset_utils import _resolve_seq_length

    return GPTSFTDatasetConfig(
        seq_length=_resolve_seq_length(config),
        dataset_root=None,
        preprocessing=ChatSFTPreprocessingConfig(loss_mode="assistant"),
        dataloader_type="batch",
        do_validation=False,
        do_test=False,
        seed=5678,
    )


def register_local_chat_jsonl_preset() -> None:
    """Register ``local-chat-jsonl`` in Megatron-Bridge ``DATASET_PRESETS``."""
    from megatron.bridge.recipes.utils.dataset_utils import DATASET_PRESETS

    DATASET_PRESETS["local-chat-jsonl"] = _local_chat_jsonl_dataset_config


def install_glm_chat_patches() -> None:
    """Idempotently install GLM chat tokenization and ``local-chat-jsonl`` preset."""
    import megatron.bridge.data.conversation_processing as cp

    if not getattr(cp.tokenize_chat_example, "_hcu_glm_chat_patched", False):
        wrapped = tokenize_chat_example_wrapper(cp.tokenize_chat_example)
        wrapped._hcu_glm_chat_patched = True
        cp.tokenize_chat_example = wrapped

    register_local_chat_jsonl_preset()
