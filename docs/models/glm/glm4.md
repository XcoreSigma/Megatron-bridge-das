# GLM-4 Dense (GLM-4-9B-0414 / GLM-4-32B-0414)

## Supported Recipes

| Model | Hardware | Recipe | Precision | Parallelism |
|---|---|---|---|---|
| GLM-4-9B-0414 | BW1000, 8 GPUs | `glm4_9b_pretrain_8gpu_bw1000_bf16_config` | BF16 | TP=2, PP=1, DP=4 |
| GLM-4-9B-0414 | BW1000, 8 GPUs | `glm4_9b_sft_8gpu_bw1000_bf16_config` | BF16 | TP=2, PP=1, DP=4 |
| GLM-4-32B-0414 | BW1000, 8 GPUs | `glm4_32b_pretrain_8gpu_bw1000_bf16_config` | BF16 | TP=2, PP=4 (`Et*15\|t*16\|t*15\|t*15L`) |
| GLM-4-32B-0414 | BW1000, 8 GPUs | `glm4_32b_sft_8gpu_bw1000_bf16_config` | BF16 | TP=2, PP=4 (`Et*15\|t*16\|t*15\|t*15L`) |
| GLM-4-32B-0414 | BW1000, 16 GPUs | `glm4_32b_pretrain_16gpu_bw1000_bf16_config` | BF16 | TP=2, PP=8 (`Et*7\|t*8\|t*8\|t*8\|t*8\|t*8\|t*7\|t*7L`) |
| GLM-4-32B-0414 | BW1000, 16 GPUs | `glm4_32b_sft_16gpu_bw1000_bf16_config` | BF16 | TP=2, PP=8 (`Et*7\|t*8\|t*8\|t*8\|t*8\|t*8\|t*7\|t*7L`) |

## Architecture Notes

- Both `GLM-4-9B-0414` and `GLM-4-32B-0414` use `Glm4ForCausalLM` (`model_type="glm4"`), adapted via `hcu_megatron.bridge.models.glm.GLM4Bridge` and `GLM4ModelProvider`:
  - Four RMSNorms per layer (sandwich norm): `input_layernorm`, `post_self_attn_layernorm`, `post_attention_layernorm`, `post_mlp_layernorm`.
  - Interleaved 50% partial RoPE (`rotary_interleaved=True`, `rotary_percent=0.5`, `apply_rope_fusion=False`).
  - Fused HF `mlp.gate_up_proj.weight` with TP-aware SwiGLU sharding (`FusedGatedMLPMapping`).
  - `num_key_value_heads=2`, so `TP <= 2`. `attention_bias=True` on 9B and `False` on 32B (handled automatically by `GLM4Bridge`).

## Quick Start

### Checkpoint Conversion / Roundtrip Verification

```bash
source env/env.sh
torchrun --nproc_per_node=2 scripts/conversion/run_conversion.py roundtrip \
  --device gpu --hf-model /path/to/GLM-4-9B-0414 --tp 2 --pp 1
```

### Pretrain & SFT

```bash
# GLM-4-9B Pretrain (8x BW1000)
LOCAL_HF_PATH=/path/to/GLM-4-9B-0414 \
  ./examples/glm/train_glm4_pretrain.sh glm4_9b_pretrain_8gpu_bw1000_bf16_config train

# GLM-4-9B SFT (8x BW1000, local-jsonl)
LOCAL_HF_PATH=/path/to/GLM-4-9B-0414 DATA_PATH=/path/to/sft_jsonl_dir \
  ./examples/glm/train_glm4_sft.sh glm4_9b_sft_8gpu_bw1000_bf16_config sft

# GLM-4-32B Pretrain (8x BW1000)
LOCAL_HF_PATH=/path/to/GLM-4-32B-0414 \
  ./examples/glm/train_glm4_pretrain.sh glm4_32b_pretrain_8gpu_bw1000_bf16_config train
```

### External RL Integration (e.g., slime)

Ensure `hcu_megatron.bridge.models` is imported (or `hcu_megatron_bridge.megatron_adaptor`) before calling `AutoBridge.from_hf_pretrained(...)` so `GLM4Bridge` is registered in `MegatronModelBridge`.

## Standard Chat Template SFT (`local-chat-jsonl`)

`Megatron-Bridge-das` automatically patches GLM chat template tokenization (`hcu_megatron.bridge.data.glm_chat`) and registers the `--dataset local-chat-jsonl` preset:

- Input format (`training.jsonl`): standard OpenAI multi-turn `messages` schema:
  ```json
  {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  ```
- Renders `[gMASK]<sop><|system|>...<|user|>...<|assistant|>...`, automatically appends trailing `eos_token` (`<|user|>`), and masks all non-assistant tokens (`loss_mode=assistant` or `last_turn`) while keeping turn-ending `<|user|>` supervised so the model stops cleanly at inference time.
- Launch script defaults to `DATASET=local-chat-jsonl` (override with `DATASET=local-jsonl` for raw `{"input", "output"}` prompt-completion JSONL).
