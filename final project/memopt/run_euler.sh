#!/usr/bin/env bash
# Submit from the memopt directory:  sbatch run_euler.sh
# Every version on every size in one job (so all numbers come from the same
# GPU): prefill N = 256 ... 8192 and decoding Nq = 1 against Nk keys, for
# d = 64 and 128. Prints only the csv lines; plot.py reads this output.
# The SM clock, power and temperature are logged in the background and
# summarized at the end (the SFF card has a 70 W power limit).
#SBATCH -p instruction
#SBATCH -J memopt
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 0-00:20:00
#SBATCH -o memopt-%j.out -e memopt-%j.err

module load nvidia/cuda
cd "$SLURM_SUBMIT_DIR"
make
echo "node $(hostname)"
./memopt info
echo "csv,version,Nq,Nk,d,qk_ms,softmax_ms,pv_ms,total_ms,gflops,max_err,status"

log="clocks-$SLURM_JOB_ID.csv"
nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu \
  --format=csv,noheader,nounits -lms 200 > "$log" &
logger=$!

for d in 64 128; do
  for v in $(./memopt list); do
    for N in 256 512 1024 2048 4096 8192; do
      ./memopt "$v" "$N" "$d" | grep '^csv'
    done
    # decoding, same Nk as ../baseline/run_compare.sh
    for Nk in 1024 4096 16384 65536; do
      ./memopt "$v" "$Nk" "$d" 1 | grep '^csv'
    done
  done
done

kill $logger
# samples with the GPU busy (> 90 %): SM clock range, max power and temp
awk -F', ' '$4 > 90 { n++; s += $1; if (!lo || $1 < lo) lo = $1
  if ($1 > hi) hi = $1; if ($2 > p) p = $2; if ($3 > t) t = $3 }
  END { if (n) printf "busy_samples %d  sm_mhz min %d avg %d max %d  " \
        "max_power_w %.1f  max_temp_c %d\n", n, lo, s / n, hi, p, t
        else print "busy_samples 0" }' "$log"
