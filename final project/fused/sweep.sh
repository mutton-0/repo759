#!/usr/bin/env bash
# The measurements of part D, on the GPU of this machine. Called by
# run_euler.sh (Slurm) and run_local.sh (no Slurm) after the build; all
# numbers of one call come from the same GPU.
#   1. test.sh: correctness of every version on awkward shapes
#   2. sweep: every fused version, and the three-kernel versions v0, v1,
#      v4m and v6 of ../memopt for reference, prefill N = 256 ... 8192 and
#      decoding Nq = 1 against Nk keys, for d = 64 and 128 (the sizes of
#      ../memopt/run_euler.sh and ../baseline/run_compare.sh)
#   3. long sequences, d = 64: N = 16384 ... 131072. The score matrix of a
#      three-kernel version is 1 GB at N = 16384 and 64 GB at N = 131072,
#      so v6 stops when the GPU memory is full; the fused versions only
#      need Q, K, V and O.
# Prints the csv lines (time) and the mem lines (device memory) of the
# fused driver. The SM clock, power and temperature are logged in the
# background and summarized at the end, as in ../memopt/run_euler.sh.
cd "$(dirname "$0")"
echo "node $(hostname)"
./fused info || exit 1

echo "## test"
bash test.sh

log="clocks-${SLURM_JOB_ID:-local}.csv"
nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu \
  --format=csv,noheader,nounits -lms 200 > "$log" &
logger=$!

FUSED=$(./fused list)
MEMOPT="v0 v1 v4m v6"
fused() { ./fused "$@" | grep -E '^(csv|mem),'; }
memopt() { [ -x ../memopt/memopt ] && ../memopt/memopt "$@" | grep '^csv'; }

echo "## sweep"
echo "csv,version,Nq,Nk,d,qk_ms,softmax_ms,pv_ms,total_ms,gflops,max_err,status"
echo "mem,version,Nq,Nk,d,qkvo_mb,workspace_mb,device_used_mb,score_matrix_mb"
for d in 64 128; do
  for N in 256 512 1024 2048 4096 8192; do
    for v in $MEMOPT; do memopt "$v" "$N" "$d"; done
    for v in $FUSED; do fused "$v" "$N" "$d"; done
  done
  for Nk in 1024 4096 16384 65536; do
    for v in $MEMOPT; do memopt "$v" "$Nk" "$d" 1; done
    for v in $FUSED; do fused "$v" "$Nk" "$d" 1; done
  done
done

echo "## long sequences"
# Windows (WDDM driver): a kernel that runs longer than about 2 s on a GPU
# that also drives a display is killed and the GPU reset (TDR). There, a
# run is skipped when the previous N (time x 4 for twice the rows and keys)
# predicts more than tdr_ms for one call. Not used on Linux / Euler.
tdr_ms=0
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) tdr_ms=1500 ;; esac
declare -A last_ms
for N in 16384 32768 65536 131072; do
  if [ -x ../memopt/memopt ]; then
    ../memopt/memopt v6 "$N" 64 > long.tmp 2>&1
    code=$?
    grep '^csv' long.tmp || echo "v6 N=$N: no result (exit $code): $(tail -n 1 long.tmp)"
    rm -f long.tmp
  fi
  for v in f2 f3a f3b f3c; do
    prev=${last_ms[$v]}
    if [ "$tdr_ms" -gt 0 ] && [ -n "$prev" ] &&
       awk -v p="$prev" -v t="$tdr_ms" 'BEGIN { exit !(4 * p > t) }'; then
      echo "$v N=$N: skipped, one call predicted $(awk -v p="$prev" 'BEGIN { printf "%.0f", 4 * p }') ms > ${tdr_ms} ms (Windows TDR)"
      last_ms[$v]=$(awk -v p="$prev" 'BEGIN { print 4 * p }')
      continue
    fi
    line=$(fused "$v" "$N" 64 --reps 3)
    echo "$line"
    last_ms[$v]=$(echo "$line" | grep '^csv' | cut -d, -f9)
  done
done

kill $logger
# samples with the GPU busy (> 90 %): SM clock range, max power and temp
awk -F', ' '$4 > 90 { n++; s += $1; if (!lo || $1 < lo) lo = $1
  if ($1 > hi) hi = $1; if ($2 > p) p = $2; if ($3 > t) t = $3 }
  END { if (n) printf "busy_samples %d  sm_mhz min %d avg %d max %d  " \
        "max_power_w %.1f  max_temp_c %d\n", n, lo, s / n, hi, p, t
        else print "busy_samples 0" }' "$log"
