#!/bin/bash

set -euo pipefail
CURRENT_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
MEGATRON_PATH=$( dirname "$( dirname "${CURRENT_DIR}" )" )
BRIDGE_ENV_SCRIPT="${BRIDGE_ENV_SCRIPT:-${MEGATRON_PATH}/env/env.sh}"

PORT=${PORT:-12345}
export LOCAL_HF_PATH=${LOCAL_HF_PATH:-/path/to/GLM-4.7-Flash}
export NVTE_USE_HIPBLASLT_GROUPEDGEMM=1
DATASET=${DATASET:-local-chat-jsonl}
DATA_PATH=${DATA_PATH:-/path/to/sft_jsonl_dir}

RECIPE=${1:-glm47_flash_sft_8gpu_bw1000_bf16_config}
MODE=${2:-dryrun}
HOSTFILE=${3:-}
NODES=${4:-1}

GPUS=${GPUS:-8}
NNODES=${NODES}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

TRAIN_ITERS=${TRAIN_ITERS:-100}
SEQ_LENGTH=${SEQ_LENGTH:-4096}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-32}

SAVE_DIR=${SAVE_DIR:-${CURRENT_DIR}/${RECIPE}}
CONFIG_DUMP=${SAVE_DIR}/${RECIPE}.yaml
mkdir -p "${SAVE_DIR}/sft_logs"
SAVE_LOG="${SAVE_DIR}/sft_logs/run_$(date +%F-%H%M).log"

COMMON_ARGS=(
    --recipe "${RECIPE}"
    --mode sft
    --dataset "${DATASET}"
    dataset.dataset_root="${DATA_PATH}"
    dataset.seq_length="${SEQ_LENGTH}"
    model.seq_length="${SEQ_LENGTH}"
    train.train_iters="${TRAIN_ITERS}"
    train.global_batch_size="${GLOBAL_BATCH_SIZE}"
    train.micro_batch_size="${MICRO_BATCH_SIZE}"
    checkpoint.pretrained_checkpoint="${LOCAL_HF_PATH}"
    logger.log_interval=1
    logger.save_config_filepath="${CONFIG_DUMP}"
)

case "${MODE}" in
    dryrun)
        source "${BRIDGE_ENV_SCRIPT}"
        export PYTHONPATH="${MEGATRON_PATH}:${PYTHONPATH}"
        python "${MEGATRON_PATH}/run_recipe.py" --dry-run "${COMMON_ARGS[@]}"
        ;;
    sft)
        if (( NNODES == 1 )); then
            source "${BRIDGE_ENV_SCRIPT}"
            export PYTHONPATH="${MEGATRON_PATH}:${PYTHONPATH}"
            torchrun --nnodes=1 --nproc_per_node="${GPUS}" \
                --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
                "${MEGATRON_PATH}/run_recipe.py" "${COMMON_ARGS[@]}" 2>&1 | tee "${SAVE_LOG}"
        else
            [[ -n "${HOSTFILE}" && -f "${HOSTFILE}" ]] || { echo "ERROR: HOSTFILE required for NNODES > 1"; exit 1; }
            MASTER_ADDR=$(head -n 1 "${HOSTFILE}" | awk "{print \$1}")
            HOSTFILE_SLOTS="${SAVE_DIR}/hostfile_slots"
            awk "{print \$1 \" slots=1\"}" "${HOSTFILE}" > "${HOSTFILE_SLOTS}"
            REMOTE_CMD="torchrun --node_rank=\${OMPI_COMM_WORLD_RANK} --nnodes=${NNODES} --nproc_per_node=${GPUS} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} ${MEGATRON_PATH}/run_recipe.py $(printf "%q " "${COMMON_ARGS[@]}")"
            mpirun -np "${NNODES}" --hostfile "${HOSTFILE_SLOTS}" \
                --allow-run-as-root --bind-to none \
                --mca plm_rsh_no_tree_spawn 1 --mca plm_rsh_args "-p ${PORT}" \
                -x PATH -x LD_LIBRARY_PATH -x LOCAL_HF_PATH -x NVTE_USE_HIPBLASLT_GROUPEDGEMM -x DATA_PATH -x MASTER_ADDR="${MASTER_ADDR}" -x MASTER_PORT="${MASTER_PORT}" \
                bash -c "source /opt/dtk/env.sh 2>/dev/null || true; source ${BRIDGE_ENV_SCRIPT}; export PYTHONPATH=${MEGATRON_PATH}:\${PYTHONPATH}; ${REMOTE_CMD}" 2>&1 | tee "${SAVE_LOG}"
        fi
        ;;
    *)
        echo "Usage: $0 <RECIPE> <dryrun|sft> [HOSTFILE] [NODES]"
        exit 1
        ;;
esac
