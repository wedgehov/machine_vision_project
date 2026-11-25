#!/usr/bin/env bash
set -euo pipefail

# Full 3-seed comparison: 2 scenarios x 2 agents x 3 seeds = 12 runs + 30-ep eval each
N_ACTORS="${N_ACTORS:-32}"
STEPS="${STEPS:-2000000}"
SEEDS=(0 1 2)

for SCENARIO in deadly_corridor my_way_home; do
  for AGENT in stack4 lstm; do
    for SEED in "${SEEDS[@]}"; do
      if [ -f "results/${SCENARIO}/${AGENT}/seed_${SEED}/eval.json" ]; then
        echo "=== Skipping completed run: ${SCENARIO}/${AGENT}/seed_${SEED} ==="
        continue
      fi

      echo "=== Training: ${SCENARIO} | ${AGENT} | seed ${SEED} ==="
      python -m src.train \
        --scenario "${SCENARIO}" \
        --agent "${AGENT}" \
        --seed "${SEED}" \
        --n-actors "${N_ACTORS}" \
        --total-steps "${STEPS}"

      SAVE_MEDIA_FLAG=""
      if [ "${SEED}" -eq 0 ]; then
        SAVE_MEDIA_FLAG="--save-media"
      fi

      python -m src.eval \
        --checkpoint "checkpoints/${SCENARIO}/${AGENT}/seed_${SEED}/final.pt" \
        --episodes 30 \
        ${SAVE_MEDIA_FLAG}
    done
  done
done

python -m src.plot
echo "=== Full sweep complete! Commit & push results/ before shutting down the pod. ==="
