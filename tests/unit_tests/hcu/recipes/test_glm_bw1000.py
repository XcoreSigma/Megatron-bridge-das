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

"""Unit tests for GLM-4-9B, GLM-4-32B, and GLM-4.7-Flash HCU bridges & BW1000 recipes."""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.enums import AttnBackend

from megatron.bridge.training.config import ConfigContainer


class _FakeAutoBridge:
    @staticmethod
    def from_hf_pretrained(path):
        return _FakeAutoBridge()

    def to_megatron_provider(self, load_weights=False):
        return SimpleNamespace()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "LOCAL_HF_PATH",
        "MODEL_HF_PATH",
        "GLM4_9B_HF_PATH",
        "GLM4_32B_HF_PATH",
        "GLM47_FLASH_HF_PATH",
    ):
        monkeypatch.delenv(key, raising=False)


def test_glm4_bridge_registration():
    import hcu_megatron.bridge.models  # noqa: F401
    from megatron.bridge import AutoBridge

    supported = AutoBridge.list_supported_models()
    assert "Glm4ForCausalLM" in supported
    assert "Glm4MoeLiteForCausalLM" in supported


def test_fused_gated_mlp_mapping_tp1_roundtrip():
    from hcu_megatron.bridge.models.glm.glm4_bridge import FusedGatedMLPMapping

    mapping = FusedGatedMLPMapping(
        megatron_param="decoder.layers.0.mlp.linear_fc1.weight",
        hf_param="model.layers.0.mlp.gate_up_proj.weight",
    )
    weight = torch.randn(16, 8)
    m_weight = mapping.hf_to_megatron(weight, megatron_module=None)
    assert torch.equal(m_weight, weight)


def test_glm4_9b_and_32b_recipes_topology(monkeypatch):
    import hcu_megatron.bridge.recipes.glm.bw1000.glm4 as glm4_mod

    monkeypatch.setattr(glm4_mod, "AutoBridge", _FakeAutoBridge)
    monkeypatch.setenv("LOCAL_HF_PATH", "/models/glm4")

    cfg_9b_pt = glm4_mod.glm4_9b_pretrain_8gpu_bw1000_bf16_config()
    assert isinstance(cfg_9b_pt, ConfigContainer)
    assert cfg_9b_pt.model.tensor_model_parallel_size == 2
    assert cfg_9b_pt.model.pipeline_model_parallel_size == 1
    assert cfg_9b_pt.model.cuda_graph_impl == "none"
    assert cfg_9b_pt.model.attention_backend is AttnBackend.auto
    assert cfg_9b_pt.logger.log_interval == 1

    cfg_9b_sft = glm4_mod.glm4_9b_sft_8gpu_bw1000_bf16_config()
    assert cfg_9b_sft.checkpoint.pretrained_checkpoint == "/models/glm4"
    assert cfg_9b_sft.tokenizer.tokenizer_model == "/models/glm4"

    cfg_32b_pt = glm4_mod.glm4_32b_pretrain_8gpu_bw1000_bf16_config()
    assert cfg_32b_pt.model.tensor_model_parallel_size == 2
    assert cfg_32b_pt.model.pipeline_model_parallel_size == 4
    assert cfg_32b_pt.model.pipeline_model_parallel_layout == "Et*14|t*17|t*16|t*14L"
    assert cfg_32b_pt.model.pipeline_dtype is torch.bfloat16
    assert cfg_32b_pt.model.recompute_method == "uniform"

    cfg_32b_16 = glm4_mod.glm4_32b_pretrain_16gpu_bw1000_bf16_config()
    assert cfg_32b_16.model.pipeline_model_parallel_size == 8
    assert cfg_32b_16.model.pipeline_model_parallel_layout == "Et*6|t*8|t*8|t*8|t*8|t*8|t*8|t*7L"


def test_glm47_flash_recipes_topology(monkeypatch):
    import hcu_megatron.bridge.recipes.glm.bw1000.glm47_flash as flash_mod

    monkeypatch.setattr(flash_mod, "AutoBridge", _FakeAutoBridge)
    monkeypatch.setenv("LOCAL_HF_PATH", "/models/glm47-flash")

    cfg_pt = flash_mod.glm47_flash_pretrain_8gpu_bw1000_bf16_config()
    assert isinstance(cfg_pt, ConfigContainer)
    assert cfg_pt.model.tensor_model_parallel_size == 1
    assert cfg_pt.model.pipeline_model_parallel_size == 4
    assert cfg_pt.model.expert_model_parallel_size == 2
    assert cfg_pt.model.moe_token_dispatcher_type == "alltoall"
    assert cfg_pt.model.moe_grouped_gemm is True
    assert cfg_pt.env_vars["NVTE_USE_HIPBLASLT_GROUPEDGEMM"] == 1

    cfg_sft = flash_mod.glm47_flash_sft_8gpu_bw1000_bf16_config()
    assert cfg_sft.model.mtp_num_layers is None
    assert cfg_sft.checkpoint.pretrained_checkpoint == "/models/glm47-flash"

    cfg_16 = flash_mod.glm47_flash_pretrain_16gpu_bw1000_bf16_config()
    assert cfg_16.model.pipeline_model_parallel_size == 2
    assert cfg_16.model.pipeline_model_parallel_layout == "Et*24|t*23mL"
    assert cfg_16.model.expert_model_parallel_size == 8


def test_glm4_generate_pipeline_layout():
    from hcu_megatron.bridge.models.glm.glm4_bridge import GLM4Bridge

    layout = GLM4Bridge.generate_pipeline_layout(61, 4, 0)
    assert len(layout) == 4
    assert layout[0][0] == "embedding"
    assert layout[-1][-1] == "loss"
    assert sum(stage.count("decoder") for stage in layout) == 61


def test_glm_chat_template_detection_and_preset():
    from hcu_megatron.bridge.data.glm_chat import (
        install_glm_chat_patches,
        is_glm_chat_template,
    )
    from megatron.bridge.recipes.utils.dataset_utils import DATASET_PRESETS

    assert is_glm_chat_template("[gMASK]<sop><|user|>\n{{ content }}<|assistant|>")
    assert not is_glm_chat_template("<|im_start|>user\n{{ content }}<|im_end|>")
    assert not is_glm_chat_template(None)

    install_glm_chat_patches()
    assert "local-chat-jsonl" in DATASET_PRESETS


def test_glm_chat_sft_masking():
    import os
    from pathlib import Path

    from hcu_megatron.bridge.data.glm_chat import install_glm_chat_patches
    from megatron.bridge.data.conversation_processing import tokenize_chat_example
    from transformers import AutoTokenizer

    install_glm_chat_patches()

    glm4_path = Path(os.environ.get("GLM4_9B_HF_PATH", "/mnt/hygon-nas/dzg-train-demo/models/GLM-4-9B-0414"))
    if glm4_path.exists():
        tok = AutoTokenizer.from_pretrained(str(glm4_path), trust_remote_code=True)
        ex = {
            "messages": [
                {"role": "system", "content": "You are a math assistant."},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4."},
                {"role": "user", "content": "Multiply by 3."},
                {"role": "assistant", "content": "12."},
            ]
        }
        out = tokenize_chat_example(ex, tok, loss_mode="assistant", return_final_assistant_start=True)
        # Trailing EOS (<|user|>) must be appended and supervised
        assert out.input_ids[-1].item() == tok.eos_token_id
        assert out.assistant_mask[-1].item() is True
        supervised = tok.decode(out.input_ids[out.assistant_mask].tolist(), skip_special_tokens=False)
        assert "4.<|user|>" in supervised
        assert "12.<|user|>" in supervised
        assert "What is 2 + 2?" not in supervised
        assert "<|assistant|>" not in supervised

        out_last = tokenize_chat_example(ex, tok, loss_mode="last_turn")
        supervised_last = tok.decode(out_last.input_ids[out_last.assistant_mask].tolist(), skip_special_tokens=False)
        assert "4." not in supervised_last
        assert "12.<|user|>" in supervised_last

    glm47_path = Path(os.environ.get("GLM47_FLASH_HF_PATH", "/mnt/hygon-nas/dzg-train-demo/models/GLM-4.7-Flash"))
    if glm47_path.exists():
        tok47 = AutoTokenizer.from_pretrained(str(glm47_path), trust_remote_code=True)
        ex47 = {
            "messages": [
                {"role": "user", "content": "Compute 12 * 13."},
                {"role": "assistant", "reasoning_content": "12*13=156", "content": "156."},
                {"role": "user", "content": "Add 4."},
                {"role": "assistant", "reasoning_content": "156+4=160", "content": "160."},
            ]
        }
        out47 = tokenize_chat_example(ex47, tok47, loss_mode="assistant", return_final_assistant_start=True)
        assert out47.input_ids[-1].item() == tok47.eos_token_id
        assert out47.assistant_mask[-1].item() is True
        sup47 = tok47.decode(out47.input_ids[out47.assistant_mask].tolist(), skip_special_tokens=False)
        assert "156.<|user|>" in sup47
        assert "156+4=160</think>160.<|endoftext|>" in sup47
        assert "<think>" not in sup47
        assert "<|assistant|>" not in sup47
