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
"""BW1000 recipes for GLM-4.7-Flash (30B-A3B MoE + MLA)."""

from __future__ import annotations

import os

import torch
from megatron.core.transformer.enums import AttnBackend

import hcu_megatron.bridge.models  # noqa: F401
from megatron.bridge import AutoBridge
from megatron.bridge.recipes.common import _pretrain_common, _sft_common
from megatron.bridge.recipes.utils.dataset_utils import default_tulu3_config
from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS
from megatron.bridge.recipes.utils.optimizer_utils import distributed_fused_adam_with_cosine_annealing
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import bf16_mixed


_GLM47_FLASH_MODEL_ID = "zai-org/GLM-4.7-Flash"


def _resolve_hf_path() -> str:
    return (
        os.environ.get("LOCAL_HF_PATH")
        or os.environ.get("MODEL_HF_PATH")
        or os.environ.get("GLM47_FLASH_HF_PATH")
        or _GLM47_FLASH_MODEL_ID
    )


def _apply_bw1000_moe_common(cfg: ConfigContainer) -> None:
    """Apply BW1000 / ROCm compatibility defaults for MoE + MLA."""
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.cuda_graph_impl = "none"
    cfg.model.use_te_rng_tracker = False
    cfg.rng.te_rng_tracker = False
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = False
    cfg.model.cross_entropy_fusion_impl = "native"
    cfg.model.bias_activation_fusion = False
    cfg.model.bias_dropout_fusion = False
    cfg.model.persist_layer_norm = True
    cfg.model.apply_rope_fusion = False
    cfg.model.gradient_accumulation_fusion = True
    cfg.model.calculate_per_token_loss = True

    # MoE settings validated on BW1000 (BF16 + hipBLASLt GroupedGEMM)
    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_router_dtype = "fp32"
    cfg.model.moe_router_force_load_balancing = False

    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.fp8_recipe = None
    if cfg.comm_overlap is not None:
        cfg.comm_overlap.tp_comm_overlap = False
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.average_in_collective = False

    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = 0
    cfg.logger.log_interval = 1

    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        "GPU_MAX_HW_QUEUES": 4,
        "NVTE_USE_HIPBLASLT_GROUPEDGEMM": 1,
    }


# ---------------------------------------------------------------------------
# Pretrain (47 layers [prime]: 1 dense + 46 MoE, 64 routed experts, MLA)
# ---------------------------------------------------------------------------


def glm47_flash_pretrain_8gpu_bw1000_bf16_config() -> ConfigContainer:
    """GLM-4.7-Flash pretraining on 8 BW1000 GPUs (TP=1, PP=4, EP=2)."""
    hf_path = _resolve_hf_path()
    cfg = _pretrain_common()

    cfg.model = AutoBridge.from_hf_pretrained(hf_path).to_megatron_provider(load_weights=False)
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = hf_path

    cfg.model.seq_length = 4096
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_layout = "Et*12|t*13|t*12|t*10mL"
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 2
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False

    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "uniform"
    cfg.model.recompute_num_layers = 1

    _apply_bw1000_moe_common(cfg)

    cfg.dataset.seq_length = 4096
    cfg.dataset.num_workers = 4
    cfg.dataset.random_seed = 1234
    cfg.rng.seed = 1234

    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 1
    cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=10,
        max_lr=1e-4,
        min_lr=1e-5,
    )
    cfg.scheduler.lr_decay_iters = 100
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.fp8_recipe = None
    cfg.optimizer.store_param_remainders = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    return cfg


def glm47_flash_sft_8gpu_bw1000_bf16_config() -> ConfigContainer:
    """GLM-4.7-Flash full SFT on 8 BW1000 GPUs (TP=1, PP=4, EP=2)."""
    hf_path = _resolve_hf_path()
    cfg = _sft_common()

    cfg.model = AutoBridge.from_hf_pretrained(hf_path).to_megatron_provider(load_weights=False)
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = hf_path

    # Disable MTP by default during SFT
    cfg.model.mtp_num_layers = None

    cfg.model.seq_length = 4096
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_layout = "Et*12|t*12|t*12|t*11L"
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 2
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False

    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "uniform"
    cfg.model.recompute_num_layers = 1

    _apply_bw1000_moe_common(cfg)

    packing_alignment = 2 * cfg.model.context_parallel_size
    cfg.dataset = default_tulu3_config(
        seq_length=4096,
        enable_offline_packing=False,
        pad_seq_to_mult=packing_alignment,
    )
    cfg.dataset.do_validation = False
    cfg.dataset.do_test = False
    cfg.dataset.seed = 1234

    cfg.rng.seed = 5678
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 1
    cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=10,
        max_lr=5e-6,
        min_lr=0.0,
    )
    cfg.scheduler.lr_decay_iters = 100
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.fp8_recipe = None
    cfg.optimizer.store_param_remainders = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.checkpoint.pretrained_checkpoint = hf_path
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    return cfg


def glm47_flash_pretrain_16gpu_bw1000_bf16_config() -> ConfigContainer:
    """GLM-4.7-Flash pretraining on 16 BW1000 GPUs (TP=1, PP=2, EP=8)."""
    cfg = glm47_flash_pretrain_8gpu_bw1000_bf16_config()
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_layout = "Et*24|t*23mL"
    cfg.model.expert_model_parallel_size = 8
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["moe_act"]
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.train.global_batch_size = 64
    return cfg


def glm47_flash_sft_16gpu_bw1000_bf16_config() -> ConfigContainer:
    """GLM-4.7-Flash full SFT on 16 BW1000 GPUs (TP=1, PP=2, EP=8)."""
    cfg = glm47_flash_sft_8gpu_bw1000_bf16_config()
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_layout = "Et*24|t*23L"
    cfg.model.expert_model_parallel_size = 8
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["moe_act"]
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.train.global_batch_size = 64
    return cfg


__all__ = [
    "glm47_flash_pretrain_8gpu_bw1000_bf16_config",
    "glm47_flash_sft_8gpu_bw1000_bf16_config",
    "glm47_flash_pretrain_16gpu_bw1000_bf16_config",
    "glm47_flash_sft_16gpu_bw1000_bf16_config",
]
