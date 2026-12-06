#!/usr/bin/env bash
# Nsight Compute counters on a machine without Slurm, from this folder:
#   bash ncu_local.sh [versions] 2>&1 | tee results/<name>.txt
# The same counters, sizes (N = 2048, d = 64) and launches as ncu_euler.sh:
# the first launch of each fused version, and with no arguments also the
# three kernels of v6 (../memopt) for reference. Run after run_local.sh (or
# make, and make in ../memopt). Needs ncu on PATH, or NCU=/path/to/ncu.
# The user needs access to the GPU performance counters (on Windows: NVIDIA
# Control Panel > Developer > Manage GPU Performance Counters > allow all
# users; otherwise ncu stops with ERR_NVGPUCTRPERM).
cd "$(dirname "$0")"
NCU=${NCU:-ncu}
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
"$NCU" --version | tail -n 1

# the metric list of ncu_euler.sh
metrics=gpu__time_duration.sum,smsp__inst_executed.sum
metrics+=,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
metrics+=,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
metrics+=,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
metrics+=,l1tex__t_requests_pipe_lsu_mem_global_op_st.sum
metrics+=,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
metrics+=,dram__bytes_read.sum,dram__bytes_write.sum
metrics+=,lts__t_sector_hit_rate.pct
metrics+=,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
metrics+=,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
metrics+=,smsp__inst_executed_op_shared_ld.sum
metrics+=,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
metrics+=,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
metrics+=,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio
metrics+=,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
metrics+=,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio

versions=${*:-f1 f2 f3a f3b f3c}
for v in $versions; do
  echo "===== $v"
  "$NCU" --metrics "$metrics" --section LaunchStats --section Occupancy \
    --launch-count 1 ./fused "$v" 2048 64
done
if [ $# -eq 0 ] && [ -x ../memopt/memopt ]; then
  echo "===== v6 (../memopt, three kernels)"
  "$NCU" --metrics "$metrics" --section LaunchStats --section Occupancy \
    --launch-count 3 ../memopt/memopt v6 2048 64
fi
