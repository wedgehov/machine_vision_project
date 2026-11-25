#!/usr/bin/env bash
set -euo pipefail

# 1-seed pilot across both scenarios and both agents (~20-30 min on an RTX 4090 / L40S)
# Override N_ACTORS if your pod has fewer/more CPU cores (e.g. N_ACTORS=64).
N_ACTORS="${N_ACTORS:-32}"
STEPS="${STEPS:-2000000}"

for SCENARIO in my_way_home deadly_corridor; do
  for AGENT in stack4 lstm; do
    echo "=== Pilot: ${SCENARIO} | ${AGENT} | seed 0 ==="
    python -m src.train \
      --scenario "${SCENARIO}" \
      --agent "${AGENT}" \
      --seed 0 \
      --n-actors "${N_ACTORS}" \
      --total-steps "${STEPS}"

    python -m src.eval \
      --checkpoint "checkpoints/${SCENARIO}/${AGENT}/seed_0/final.pt" \
      --episodes 30 \
      --save-media
  done
done

python -m src.plot
echo "=== Pilot finished. Inspect results/ and report/figures/ before launching full sweep. ==="
