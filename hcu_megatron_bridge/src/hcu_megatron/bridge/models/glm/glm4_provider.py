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

"""Model provider and custom layer specification for dense GLM-4 (Glm4ForCausalLM).

Dense GLM-4 models (e.g., GLM-4-9B-0414 and GLM-4-32B-0414) use a four-RMSNorm
sandwich-norm Transformer block:

    h = x + PostSelfAttnNorm(Attn(InputNorm(x)))
    o = h + PostMLPNorm(MLP(PostAttnNorm(h)))

Unlike Gemma2/Gemma3, GLM-4 uses standard RMSNorm (non-zero-centered gamma),
SwiGLU activation, 50% partial interleaved RoPE, and optional QKV bias (enabled
on 9B, disabled on 32B) with no linear projection bias on o_proj / MLP.
"""

from dataclasses import dataclass
from typing import Callable, Union

import torch.nn.functional as F
from megatron.core.extensions.transformer_engine import (
    TEDotProductAttention,
    TELayerNormColumnParallelLinear,
)
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.transformer import (
    ModuleSpec,
    TransformerLayer,
    TransformerLayerSubmodules,
)
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules

from megatron.bridge.models.common.te_layers import TERowParallelLinearLayerNorm
from megatron.bridge.models.gpt_provider import GPTModelProvider


def glm4_layer_spec(config: "GPTModelProvider") -> ModuleSpec:  # noqa: ARG001
    """Transformer layer spec for dense GLM-4 with 4x RMSNorm sandwich norm."""
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=TELayerNormColumnParallelLinear,
                    core_attention=TEDotProductAttention,
                    linear_proj=TERowParallelLinearLayerNorm,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=TELayerNormColumnParallelLinear,
                    linear_fc2=TERowParallelLinearLayerNorm,
                ),
            ),
            mlp_bda=get_bias_dropout_add,
        ),
    )


@dataclass
class GLM4ModelProvider(GPTModelProvider):
    """Configuration provider for dense GLM-4 models (GLM-4-9B-0414 / GLM-4-32B-0414)."""

    normalization: str = "RMSNorm"
    activation_func: Callable = F.silu
    gated_linear_unit: bool = True
    add_bias_linear: bool = False
    add_qkv_bias: bool = True
    layernorm_zero_centered_gamma: bool = False
    position_embedding_type: str = "rope"
    rotary_interleaved: bool = True
    rotary_percent: float = 0.5
    rotary_base: int = 10000
    apply_rope_fusion: bool = False
    share_embeddings_and_output_weights: bool = False
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    transformer_layer_spec: Union[ModuleSpec, Callable[["GPTModelProvider"], ModuleSpec]] = glm4_layer_spec
