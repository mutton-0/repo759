#!/usr/bin/env bash
# Submit from the baseline directory:  sbatch run_compare.sh
# Same problem sizes on the CPU versions, PyTorch (CPU) and the CUDA versions
# of ../PartB, ../memopt and ../fused in one job (one GPU), so they can go in one plot
# (plot.py). Ends with the OpenMP thread scaling (plot_threads.py).
# PyTorch is expected in ~/venv-torch (CPU build) and ~/venv-torch-cuda (CUDA
# build, run on the same GPU as the kernels).
#SBATCH -p instruction
#SBATCH -J compare
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 0-00:30:00
#SBATCH -o compare-%j.out -e compare-%j.err

module load nvidia/cuda
cd "$SLURM_SUBMIT_DIR"
make bench bench_b
(cd ../memopt && make)
(cd ../fused && make)
PY=$HOME/venv-torch/bin/python
PY_GPU=$HOME/venv-torch-cuda/bin/python
$PY_GPU -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
D=64
B="b_naive b_tiled b_tiled_warp"
GPU="v0 v1 v3 v4b v4m v6"
FUSED="f2 f3b f3c fused"
DUMP=dump_$SLURM_JOB_ID
hostname
../memopt/memopt info

run_point() {  # Nk Nq
  NK=$1; NQ=$2
  mkdir -p $DUMP
  OMP_NUM_THREADS=8 ./bench cpu_omp $NK $D $NQ --dump $DUMP
  ./bench cpu_serial $NK $D $NQ
  ./bench cpu_blocked $NK $D $NQ
  OMP_NUM_THREADS=8 ./bench cpu_blocked_omp $NK $D $NQ
  $PY torch_ref.py $DUMP $NK $D $NQ --threads 8
  $PY_GPU torch_ref.py $DUMP $NK $D $NQ --device cuda
  for v in $B; do ./bench_b $v $NK $D $NQ; done
  for v in $GPU; do ../memopt/memopt $v $NK $D $NQ; done
  for v in $FUSED; do ../fused/fused $v $NK $D $NQ; done
}

echo "## prefill"
for N in 256 512 1024 2048 4096 8192; do run_point $N $N; done
echo "## decoding"
for NK in 1024 4096 16384 65536; do run_point $NK 1; done
echo "## thread scaling, N = 4096"
for T in 1 2 4 8; do
  for r in 1 2 3; do
    OMP_NUM_THREADS=$T ./bench cpu_omp 4096 $D
    OMP_NUM_THREADS=$T ./bench cpu_blocked_omp 4096 $D
  done
done
rm -rf $DUMP
