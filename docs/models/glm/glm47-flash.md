# GLM-4.7-Flash (30B-A3B MoE + MLA)

## Supported Recipes

| Hardware | Recipe | Precision | Parallelism |
|---|---|---|---|
| BW1000, 8 GPUs | `glm47_flash_pretrain_8gpu_bw1000_bf16_config` | BF16 | TP=1, PP=4, EP=2 (`Et*12\|t*12\|t*12\|t*11mL` / `Et*12\|t*12\|t*12\|t*11L`) |
| BW1000, 8 GPUs | `glm47_flash_sft_8gpu_bw1000_bf16_config` | BF16 | TP=1, PP=4, EP=2 (`Et*12\|t*12\|t*12\|t*11mL` / `Et*12\|t*12\|t*12\|t*11L`) |
| BW1000, 16 GPUs | `glm47_flash_pretrain_16gpu_bw1000_bf16_config` | BF16 | TP=1, PP=2 (`Et*24\|t*23mL`), EP=8 |
| BW1000, 16 GPUs | `glm47_flash_sft_16gpu_bw1000_bf16_config` | BF16 | TP=1, PP=2 (`Et*24\|t*23L`), EP=8 |

## Architecture Notes

- Uses `Glm4MoeLiteForCausalLM` (`model_type="glm4_moe_lite"`), backed by `GLM47FlashBridge`.
- 47 layers (1 dense + 46 MoE) + 1 MTP layer, 64 routed experts (top-4) + 1 shared expert, MLA (`num_attention_heads=20`, `q_lora_rank=768`, `kv_lora_rank=512`).
- Uses `NVTE_USE_HIPBLASLT_GROUPEDGEMM=1`, `moe_token_dispatcher_type="alltoall"`, and precision-aware optimizer on BW1000.

## Quick Start

```bash
# Pretrain (8x BW1000)
LOCAL_HF_PATH=/path/to/GLM-4.7-Flash \
  ./examples/glm/train_glm47_flash_pretrain.sh glm47_flash_pretrain_8gpu_bw1000_bf16_config train

# SFT (8x BW1000, local-jsonl)
LOCAL_HF_PATH=/path/to/GLM-4.7-Flash DATA_PATH=/path/to/sft_jsonl_dir \
  ./examples/glm/train_glm47_flash_sft.sh glm47_flash_sft_8gpu_bw1000_bf16_config sft
```

## Standard Thinking Chat Template SFT (`local-chat-jsonl`)

`Megatron-Bridge-das` automatically patches GLM-4.7-Flash chat template tokenization (`hcu_megatron.bridge.data.glm_chat`) and registers the `--dataset local-chat-jsonl` preset:

- Input format (`training.jsonl`): standard multi-turn `messages` schema supporting both `reasoning_content` and inline `<think>...</think>` as well as `tool_calls` / `tool` turns:
  ```json
  {"messages": [{"role": "user", "content": "Compute 12 * 13."}, {"role": "assistant", "reasoning_content": "12*13=156", "content": "156."}]}
  ```
- Aligns `loss_mask` strictly with GLM-4.7-Flash inference prompts (`add_generation_prompt=True`):
  - Thinking turns: `<|assistant|><think>` masked (`0`), `reasoning</think>answer<|endoftext|>` (or `<|user|>` / `<|observation|>`) supervised (`1`).
  - Non-thinking / cleared-history turns: `<|assistant|></think>` masked (`0`), `answer<|user|>` / `answer<|endoftext|>` supervised (`1`).
- Automatically appends trailing `eos_token` (`<|endoftext|>`) on conversations ending with an assistant turn.
