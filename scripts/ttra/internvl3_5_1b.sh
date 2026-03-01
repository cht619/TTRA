#!/bin/bash
set -x
export NCCL_CUMEM_HOST_ENABLE=0

export RAY_MASTER_PORT=6379
export RAY_DASHBOARD_PORT=8265
export MASTER_PORT=34235
export TF_CPP_MIN_LOG_LEVEL=3
WORLD_SIZE=1 # 一个机器

# ====== 单机兜底（关键修复）======
export RANK=${RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export NUM_GPUS_PER_NODE=4

# Set up the Ray temporary directory
export RAY_TMPDIR=/tmp/ray
rm -rf ${RAY_TMPDIR}
mkdir -p ${RAY_TMPDIR}

# Set the task name
CURRENT_PATH=$(pwd)
PROJECT_NAME=internvl3_5_1b
TASK_NAME=$(basename "$0")
TASK_NAME=ttra
echo "TASK_NAME: $TASK_NAME"
echo "PROJECT_NAME: $PROJECT_NAME"

export OUTPUT_PATH=${CURRENT_PATH}/Run/${PROJECT_NAME}/${TASK_NAME}
export JOBLOG=${OUTPUT_PATH}/training.log
RAY_WORKING_DIR="${OUTPUT_PATH}/ray_working_dir/"

# Create output directory if it does not exist
mkdir -p ${OUTPUT_PATH}
mkdir -p ${RAY_WORKING_DIR}


# Set up environment variables
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export TRITON_CACHE_DIR="/tmp/ray"
export VLLM_CACHE_ROOT="/tmp/ray"

echo "start ray worker" &>> ${JOBLOG}

# ====== Ray 启动（更稳）======
# 可选：清理旧 ray，避免“端口已占用/残留 session”
ray stop --force &>> ${JOBLOG} || true

if [ "$RANK" -eq 0 ]; then
    ray start --head \
        --port=$RAY_MASTER_PORT \
        --dashboard-host=0.0.0.0 \
        --dashboard-port=$RAY_DASHBOARD_PORT \
        --num-gpus $NUM_GPUS_PER_NODE &>> ${JOBLOG}
    echo "Main node finished" | tee -a ${JOBLOG}
else
    sleep 10
    echo "Node started" | tee -a ${JOBLOG}
    # 注意：这里不要 --block，否则脚本不会继续往下走提交 job
    ray start --address="$MASTER_ADDR:$RAY_MASTER_PORT" \
        --num-gpus $NUM_GPUS_PER_NODE &>> ${JOBLOG}
fi

echo "submit ray job" &>> ${JOBLOG}

# 建议加一句检查
ray status | tee -a ${JOBLOG}
ray list nodes | tee -a ${JOBLOG}
echo "MASTER_ADDR=$MASTER_ADDR RANK=$RANK" | tee -a ${JOBLOG}

sleep 30
ray status
ray list nodes
echo $MASTER_ADDR

# Dynamically compute the number of nodes and total GPU engines
MICRO_TRAIN_BATCH_SIZE=32
MICRO_ROLLOUT_BATCH_SIZE=32
ROLLOUT_BATCH_SIZE=256
N_SAMPLES_PER_PROMPT=4
TENSOR_PARALLEL=1
SEQUENCE_PARALLEL=2
PPO_MINI_BATCH_SIZE=32
RAY_ADDRESS="http://${MASTER_ADDR}:${RAY_DASHBOARD_PORT}"

use_dynamic_bsz=True

MODEL_PATH="./data/Pth/HuggingFaceModel/OpenGVLab/InternVL3_5-1B"


all_datasets=("MathVision" "MathVerse_MINI" "MathVista_MINI" "WeMath" "DynaMath")
# all_datasets=("MathVision")


for data in ${all_datasets[@]}
do
    export OUTPUT_PATH=${CURRENT_PATH}/Run/${PROJECT_NAME}/ttra/${data}
    mkdir -p ${OUTPUT_PATH}
# ===== Submit the ray job =====
    ray job submit --address=${RAY_ADDRESS} \
        -- python3 -m verl.trainer.main_tta \
        reward_model.reward_manager=majority_voting \
        actor_rollout_ref.actor.tta_strategy=ttra \
        data.dataset_name=${data} \
        data.train_batch_size=${ROLLOUT_BATCH_SIZE} \
        data.max_prompt_length=2048 \
        data.max_response_length=2048 \
        data.filter_overlong_prompts=True \
        data.filter_overlong_prompts_workers=8 \
        data.truncation='error' \
        data.image_key=images \
        data.trust_remote_code=True \
        actor_rollout_ref.model.path=${MODEL_PATH}  \
        actor_rollout_ref.model.trust_remote_code=True \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=20480 \
        actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_TRAIN_BATCH_SIZE} \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.actor.kl_loss_coef=0.0 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.fsdp_size=16 \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=${SEQUENCE_PARALLEL} \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MICRO_ROLLOUT_BATCH_SIZE} \
        actor_rollout_ref.rollout.tensor_model_parallel_size=${TENSOR_PARALLEL} \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
        actor_rollout_ref.rollout.enable_chunked_prefill=False \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=True \
        actor_rollout_ref.rollout.n=${N_SAMPLES_PER_PROMPT} \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MICRO_TRAIN_BATCH_SIZE} \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        actor_rollout_ref.ref.ulysses_sequence_parallel_size=${SEQUENCE_PARALLEL} \
        actor_rollout_ref.actor.loss_agg_mode=token-mean \
        algorithm.use_kl_in_reward=False \
        algorithm.kl_ctrl.kl_coef=0.0 \
        trainer.critic_warmup=0 \
        trainer.default_local_dir=${OUTPUT_PATH} \
        trainer.logger=['console'] \
        trainer.project_name=${PROJECT_NAME} \
        trainer.experiment_name=${TASK_NAME} \
        trainer.n_gpus_per_node=${NUM_GPUS_PER_NODE} \
        trainer.nnodes=1 \
        trainer.val_before_train=False \
        trainer.rollout_data_dir=${OUTPUT_PATH}/rollouts \
        trainer.total_epochs=1 2>&1 | tee ${JOBLOG}
done