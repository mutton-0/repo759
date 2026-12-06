#!/usr/bin/env bash
# Submit from the fused directory:  sbatch ncu_euler.sh f1 f2 f3b
# Nsight Compute counters for the first launches of each given version
# (N = 2048, d = 64), the counters of ../memopt/ncu_euler.sh, so the fused
# kernels can be put next to the three kernels of v6: global sectors per
# request, DRAM traffic, shared-memory bank conflicts and shared-load
# wavefronts per shared-load instruction (1 = no conflict), FFMA count, and
# the launch / occupancy sections (registers, shared memory, occupancy).
# With no arguments: f1 f2 f3a f3b f3c, and v6 of ../memopt for reference.
#SBATCH -p instruction
#SBATCH -J fused-ncu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 0-00:20:00
#SBATCH -o fused-ncu-%j.out -e fused-ncu-%j.err

module load nvidia/cuda
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
make || exit 1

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
  ncu --metrics "$metrics" --section LaunchStats --section Occupancy \
    --launch-count 1 ./fused "$v" 2048 64
done
if [ $# -eq 0 ] && (cd ../memopt && make); then
  echo "===== v6 (../memopt, three kernels)"
  ncu --metrics "$metrics" --section LaunchStats --section Occupancy \
    --launch-count 3 ../memopt/memopt v6 2048 64
fi
