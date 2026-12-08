#!/usr/bin/env bash
set -euo pipefail

# 1-seed pilot across both scenarios and both agents.
# Optional quick check before a full sweep (not used for the results in the report).
# MAX_PARALLEL=4 runs all 4 jobs at once on one GPU; this needs roughly 16+ CPU cores.
# Override for smaller instances, e.g.: MAX_PARALLEL=2 bash scripts/run_pilot.sh
MAX_PARALLEL="${MAX_PARALLEL:-4}"
N_ACTORS="${N_ACTORS:-32}"
STEPS="${STEPS:-2000000}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p logs

run_one() {
  local scenario="$1"
  local agent="$2"
  local seed="$3"
  local logfile="logs/pilot_${scenario}_${agent}_seed${seed}.log"

  echo "[$(date +%H:%M:%S)] START ${scenario} | ${agent} | seed=${seed} (log: ${logfile})"
  {
    python -m src.train \
      --scenario "${scenario}" \
      --agent "${agent}" \
      --seed "${seed}" \
      --n-actors "${N_ACTORS}" \
      --total-steps "${STEPS}"

    python -m src.eval \
      --checkpoint "checkpoints/${scenario}/${agent}/seed_${seed}/final.pt" \
      --episodes 30 \
      --save-media
  } > "${logfile}" 2>&1
  echo "[$(date +%H:%M:%S)] DONE  ${scenario} | ${agent} | seed=${seed}"
}

pids=()
names=()
failed=0

for SCENARIO in my_way_home deadly_corridor; do
  for AGENT in stack4 lstm; do
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_PARALLEL}" ]; do
      sleep 5
    done
    run_one "${SCENARIO}" "${AGENT}" 0 &
    pids+=("$!")
    names+=("${SCENARIO}/${AGENT}/seed_0")
  done
done

for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "ERROR: Job failed -> ${names[$i]} (check logs/)"
    failed=1
  fi
done

if [ "${failed}" -ne 0 ]; then
  echo "Pilot finished with errors. Inspect logs/ before continuing."
  exit 1
fi

python -m src.plot
echo "=== Pilot complete! Inspect results/ and report/figures/ (or tail logs/*.log). ==="
