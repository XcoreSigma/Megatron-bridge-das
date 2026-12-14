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

"""Megatron Bridge for dense GLM-4 models (Glm4ForCausalLM).

Supports:
- zai-org/GLM-4-9B-0414 (40 layers, GQA 32/2, attention_bias=True)
- zai-org/GLM-4-32B-0414 (61 layers, GQA 48/2, attention_bias=False)

Key architectural specifics handled by this bridge:
- Four RMSNorms per layer (sandwich norm):
  - input_layernorm -> self_attention.linear_qkv.layer_norm_weight
  - post_self_attn_layernorm -> self_attention.linear_proj.post_layernorm.weight
  - post_attention_layernorm -> mlp.linear_fc1.layer_norm_weight
  - post_mlp_layernorm -> mlp.linear_fc2.post_layernorm.weight
- Fused HF ``mlp.gate_up_proj.weight`` mapped with TP-aware SwiGLU sharding
  (each TP rank receives ``[gate_shard; up_shard]``).
- Interleaved 50% partial RoPE (``rotary_interleaved=True``, ``rotary_percent=0.5``).
- Optional QKV bias controlled by ``hf_config.attention_bias``.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core.models.gpt.gpt_model import GPTModel

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    MegatronParamMapping,
    QKVMapping,
    _module_uses_fsdp,
)
from megatron.bridge.models.conversion.utils import get_module_and_param_from_name
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM

from hcu_megatron.bridge.models.glm.glm4_provider import GLM4ModelProvider, glm4_layer_spec

try:
    from torch.distributed.tensor import DTensor
except ImportError:
    DTensor = None

try:
    from transformers import Glm4ForCausalLM as _GLM4_SOURCE
except ImportError:
    _GLM4_SOURCE = "Glm4ForCausalLM"


# Register TERowParallelLinearLayerNorm as row-parallel for AutoMapping
AutoMapping.register_module_type("TERowParallelLinearLayerNorm", "row")


class FusedGatedMLPMapping(MegatronParamMapping[torch.Tensor]):
    """TP-aware mapping for a fused HF ``gate_up_proj`` tensor <-> Megatron SwiGLU ``linear_fc1``.

    HuggingFace Glm4MLP stores ``gate_up_proj.weight`` with shape
    ``[2 * intermediate_size, hidden_size]`` where the first half is ``gate``
    and the second half is ``up``.

    Under TP > 1, Megatron-Core expects each TP rank ``i`` to hold
    ``[gate_shard_i; up_shard_i]`` along dim 0 so local SwiGLU chunking works.
    """

    def __init__(self, megatron_param: str, hf_param: str):
        super().__init__(megatron_param, hf_param)

    def hf_to_megatron(
        self,
        hf_weights: torch.Tensor,
        megatron_module: nn.Module,
    ) -> torch.Tensor:
        if self.tp_size == 1:
            return hf_weights

        normalized_param = self._normalize_expert_param_name(self.megatron_param)
        _, target_param = get_module_and_param_from_name(megatron_module, normalized_param)

        if self.tp_rank == 0:
            if hf_weights.shape[0] % 2 != 0:
                raise ValueError(f"Expected even dim 0 for fused gate_up_proj, got shape {tuple(hf_weights.shape)}")
            gate, up = torch.chunk(hf_weights, 2, dim=0)
            if gate.shape[0] % self.tp_size != 0:
                raise ValueError(
                    f"Cannot evenly split gate/up dim 0 ({gate.shape[0]}) across {self.tp_size} TP ranks"
                )
            gate_splits = torch.chunk(gate, self.tp_size, dim=0)
            up_splits = torch.chunk(up, self.tp_size, dim=0)
            splits = [torch.cat([gate_splits[i], up_splits[i]], dim=0) for i in range(self.tp_size)]
        else:
            splits = None

        if DTensor is not None and isinstance(target_param, DTensor):
            output_shape = target_param.orig_param.shape
        else:
            output_shape = target_param.shape

        return self.scatter_to_tp_ranks(
            splits,
            output_shape,
            target_param.dtype,
            target_param.device,
        )

    def megatron_to_hf(
        self,
        megatron_weights: Optional[torch.Tensor],
        megatron_module: Optional[nn.Module],
    ) -> Dict[str, torch.Tensor]:
        megatron_weights = self.broadcast_from_pp_rank(megatron_weights, cache_key=str(self.hf_param))
        if megatron_weights is None:
            return {}

        megatron_weights = self.maybe_dequantize(megatron_weights)

        if self.tp_size == 1:
            fused = megatron_weights
        else:
            if megatron_module is not None and _module_uses_fsdp(megatron_module):
                gathered_shards = torch.chunk(megatron_weights, self.tp_size, dim=0)
            else:
                gathered_shards = self.gather_from_tp_ranks(megatron_weights)

            gate_parts = []
            up_parts = []
            for shard in gathered_shards:
                gate_shard, up_shard = torch.chunk(shard, 2, dim=0)
                gate_parts.append(gate_shard)
                up_parts.append(up_shard)
            fused = torch.cat([torch.cat(gate_parts, dim=0), torch.cat(up_parts, dim=0)], dim=0)

        return {str(self.hf_param): fused}


@MegatronModelBridge.register_bridge(
    source=_GLM4_SOURCE,
    target=GPTModel,
    provider=GLM4ModelProvider,
    model_type="glm4",
)
class GLM4Bridge(MegatronModelBridge):
    """Megatron Bridge for dense GLM-4 Causal LM (GLM-4-9B-0414 / GLM-4-32B-0414)."""

    @staticmethod
    def generate_pipeline_layout(num_layers: int, pp: int, mtp_layers: int = 0) -> list[list[str]]:
        """Generate a balanced pipeline layout for uneven layer counts (e.g., 61 layers on GLM-4-32B)."""
        base, rem = divmod(num_layers, pp)
        stages = []
        for idx in range(pp):
            count = base + (1 if idx < rem else 0)
            stage = ["embedding"] if idx == 0 else []
            stage.extend(["decoder"] * count)
            if idx == pp - 1:
                stage.extend(["mtp"] * mtp_layers)
                stage.append("loss")
            stages.append(stage)
        return stages

    def provider_bridge(self, hf_pretrained: PreTrainedCausalLM) -> GLM4ModelProvider:
        provider = super().provider_bridge(hf_pretrained)
        hf_config = hf_pretrained.config

        provider.transformer_layer_spec = glm4_layer_spec
        provider.normalization = "RMSNorm"
        provider.layernorm_zero_centered_gamma = False
        provider.activation_func = F.silu
        provider.gated_linear_unit = True
        provider.add_bias_linear = False
        provider.add_qkv_bias = bool(getattr(hf_config, "attention_bias", False))
        provider.share_embeddings_and_output_weights = bool(getattr(hf_config, "tie_word_embeddings", False))

        provider.position_embedding_type = "rope"
        provider.rotary_interleaved = True
        provider.rotary_percent = float(getattr(hf_config, "partial_rotary_factor", 0.5))
        provider.rotary_base = float(getattr(hf_config, "rope_theta", 10000.0))
        provider.apply_rope_fusion = False

        provider.hidden_dropout = 0.0
        provider.attention_dropout = float(getattr(hf_config, "attention_dropout", 0.0))
        provider.autocast_dtype = torch.bfloat16

        return provider

    @classmethod
    def megatron_to_hf_config(cls, provider: GLM4ModelProvider) -> dict:
        hf_config = super().megatron_to_hf_config(provider)
        hf_config["model_type"] = "glm4"
        hf_config["architectures"] = ["Glm4ForCausalLM"]
        hf_config["attention_bias"] = bool(provider.add_qkv_bias)
        hf_config["partial_rotary_factor"] = float(provider.rotary_percent)
        hf_config["rope_theta"] = float(provider.rotary_base)
        hf_config["hidden_act"] = "silu"
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        param_mappings = {
            "embedding.word_embeddings.weight": "model.embed_tokens.weight",
            "output_layer.weight": "lm_head.weight",
            "decoder.final_layernorm.weight": "model.norm.weight",
            "decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.layers.*.input_layernorm.weight",
            "decoder.layers.*.self_attention.linear_proj.post_layernorm.weight": (
                "model.layers.*.post_self_attn_layernorm.weight"
            ),
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.layers.*.post_attention_layernorm.weight",
            "decoder.layers.*.mlp.linear_fc2.post_layernorm.weight": "model.layers.*.post_mlp_layernorm.weight",
            "decoder.layers.*.self_attention.linear_proj.weight": "model.layers.*.self_attn.o_proj.weight",
            "decoder.layers.*.mlp.linear_fc2.weight": "model.layers.*.mlp.down_proj.weight",
        }

        mapping_list = [
            AutoMapping(megatron_param=megatron_param, hf_param=hf_param)
            for megatron_param, hf_param in param_mappings.items()
        ]

        mapping_list.append(
            QKVMapping(
                megatron_param="decoder.layers.*.self_attention.linear_qkv.weight",
                q="model.layers.*.self_attn.q_proj.weight",
                k="model.layers.*.self_attn.k_proj.weight",
                v="model.layers.*.self_attn.v_proj.weight",
            )
        )

        hf_config = getattr(self, "hf_config", None)
        if hf_config is None or getattr(hf_config, "attention_bias", False):
            mapping_list.append(
                QKVMapping(
                    megatron_param="decoder.layers.*.self_attention.linear_qkv.bias",
                    q="model.layers.*.self_attn.q_proj.bias",
                    k="model.layers.*.self_attn.k_proj.bias",
                    v="model.layers.*.self_attn.v_proj.bias",
                )
            )

        mapping_list.append(
            FusedGatedMLPMapping(
                megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
                hf_param="model.layers.*.mlp.gate_up_proj.weight",
            )
        )

        return MegatronMappingRegistry(*mapping_list)
