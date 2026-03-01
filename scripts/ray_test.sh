ray stop --force

ray start --head \
  --port=6379 \
  --include-dashboard=True \
  --dashboard-host=127.0.0.1 \
  --dashboard-port=8265 \
  --num-gpus 4


 # ray stop
