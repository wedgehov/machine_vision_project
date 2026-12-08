#!/usr/bin/env bash
set -euo pipefail

# Full 3-seed comparison: 2 scenarios x 2 agents x 3 seeds = 12 runs + 30-ep eval each.
# Automatically skips any run that already has results/<scenario>/<agent>/seed_<seed>/eval.json
# (so after the pilot completes seed 0, this runs only the remaining 8 runs).
# On AWS g6e.8xlarge (32 vCPUs, 1x L40S 48GB), MAX_PARALLEL=4 finishes the remaining 8 runs in ~35-50 min.
MAX_PARALLEL="${MAX_PARALLEL:-4}"
N_ACTORS="${N_ACTORS:-32}"
STEPS="${STEPS:-2000000}"
# Optional subsets, e.g. SCENARIOS="my_way_home" AGENTS="lstm" SEEDS="0 1 2"
read -r -a SCENARIOS <<< "${SCENARIOS:-deadly_corridor my_way_home}"
read -r -a AGENTS <<< "${AGENTS:-stack4 lstm}"
read -r -a SEEDS <<< "${SEEDS:-0 1 2}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p logs

run_one() {
  local scenario="$1"
  local agent="$2"
  local seed="$3"
  local logfile="logs/sweep_${scenario}_${agent}_seed${seed}.log"

  echo "[$(date +%H:%M:%S)] START ${scenario} | ${agent} | seed=${seed} (log: ${logfile})"
  {
    python -m src.train \
      --scenario "${scenario}" \
      --agent "${agent}" \
      --seed "${seed}" \
      --n-actors "${N_ACTORS}" \
      --total-steps "${STEPS}"

    local save_media_flag=""
    if [ "${seed}" -eq 0 ]; then
      save_media_flag="--save-media"
    fi

    python -m src.eval \
      --checkpoint "checkpoints/${scenario}/${agent}/seed_${seed}/final.pt" \
      --episodes 30 \
      ${save_media_flag}
  } > "${logfile}" 2>&1
  echo "[$(date +%H:%M:%S)] DONE  ${scenario} | ${agent} | seed=${seed}"
}

pids=()
names=()
failed=0

for SCENARIO in "${SCENARIOS[@]}"; do
  for AGENT in "${AGENTS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      if [ -f "results/${SCENARIO}/${AGENT}/seed_${SEED}/eval.json" ]; then
        echo "[$(date +%H:%M:%S)] SKIP  ${SCENARIO} | ${AGENT} | seed=${SEED} (already evaluated)"
        continue
      fi

      while [ "$(jobs -rp | wc -l)" -ge "${MAX_PARALLEL}" ]; do
        sleep 5
      done
      run_one "${SCENARIO}" "${AGENT}" "${SEED}" &
      pids+=("$!")
      names+=("${SCENARIO}/${AGENT}/seed_${SEED}")
    done
  done
done

for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "ERROR: Job failed -> ${names[$i]} (check logs/)"
    failed=1
  fi
done

if [ "${failed}" -ne 0 ]; then
  echo "Sweep finished with errors. Inspect logs/ before shutting down."
  exit 1
fi

python -m src.plot
echo "=== Full sweep complete! Commit & push results/ before terminating the EC2 instance. ==="
