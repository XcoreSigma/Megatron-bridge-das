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
# ruff: noqa: F401
"""Compatibility aliases for GLM-4 BW1000 recipes."""

from __future__ import annotations

from hcu_megatron.bridge.recipes.glm.bw1000.glm4 import (
    glm4_9b_pretrain_8gpu_bw1000_bf16_config,
    glm4_9b_sft_8gpu_bw1000_bf16_config,
    glm4_32b_pretrain_8gpu_bw1000_bf16_config,
    glm4_32b_sft_8gpu_bw1000_bf16_config,
    glm4_32b_pretrain_16gpu_bw1000_bf16_config,
    glm4_32b_sft_16gpu_bw1000_bf16_config,
)


__all__ = [
    "glm4_9b_pretrain_8gpu_bw1000_bf16_config",
    "glm4_9b_sft_8gpu_bw1000_bf16_config",
    "glm4_32b_pretrain_8gpu_bw1000_bf16_config",
    "glm4_32b_sft_8gpu_bw1000_bf16_config",
    "glm4_32b_pretrain_16gpu_bw1000_bf16_config",
    "glm4_32b_sft_16gpu_bw1000_bf16_config",
]
