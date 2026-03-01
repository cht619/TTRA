#!/bin/bash


ulimit -n 65535

echo "ulimit now = $(ulimit -n)"

CMD="scripts/eata/run_all.sh"

while pgrep -f "$CMD" > /dev/null; do
    echo "$CMD is still running..."
    sleep 1200  # 每 20 分钟检查一次
done

export NCCL_CUMEM_HOST_ENABLE=0

# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=INIT,ENV
# export NCCL_P2P_DISABLE=1 # 禁止这两个才能跑？
# export NCCL_SHM_DISABLE=1

export CUDA_VISIBLE_DEVICES=4,5,6,7

set -e

scripts=(
  scripts/ttra/internvl3_5_1b.sh
  scripts/ttra/internvl3_5_2b.sh
  scripts/ttra/internvl3_5_4b.sh
)

for script in "${scripts[@]}"; do
  echo "========== Running $script =========="
  bash "$script"
done

echo "All scripts finished."
# defscrollback 50000
