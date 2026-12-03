#!/usr/bin/env bash
# Submit from the memopt directory:  sbatch ncu_pv.sh
# Nsight Compute on the pv kernel only, in steady state: the 6th pv launch
# (after warm-up), with --cache-control none so the L2 keeps what the
# previous kernels left in it. By default ncu flushes the caches before
# every kernel, which would hide the L2 effects looked at here.
#   1. decoding (Nq = 1, Nk = 16384 and 65536, d = 64): v1, v4m, v6
#   2. prefill (N = 4096, d = 64): v4m and v6, without / with double buffer
#SBATCH -p instruction
#SBATCH -J memopt-ncu-pv
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 0-00:20:00
#SBATCH -o memopt-ncu-pv-%j.out -e memopt-ncu-pv-%j.err

module load nvidia/cuda
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
make

metrics=gpu__time_duration.sum,dram__bytes_read.sum
metrics+=,lts__t_sector_hit_rate.pct,launch__grid_size
metrics+=,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
metrics+=,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio

run() {  # version and sizes, as for ./memopt
  echo "===== $*"
  ncu --cache-control none --metrics "$metrics" --kernel-name regex:pv_ \
    --launch-skip 5 --launch-count 1 ./memopt "$@" | grep -E '^csv|  pv_|__'
}

for v in v1 v4m v6; do
  for Nk in 16384 65536; do
    run "$v" "$Nk" 64 1
  done
done
for v in v4m v6; do
  run "$v" 4096 64
done
