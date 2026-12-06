#!/usr/bin/env bash
# Submit from the fused directory:  sbatch run_euler.sh
# Builds the fused versions and ../memopt (the three-kernel reference) and
# runs sweep.sh in one job, so all numbers come from the same GPU: the
# shape test, the sweep over N and Nk for d = 64 and 128, and the long
# sequences. About 10 minutes.
#SBATCH -p instruction
#SBATCH -J fused
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 0-00:30:00
#SBATCH -o fused-%j.out -e fused-%j.err

module load nvidia/cuda
cd "$SLURM_SUBMIT_DIR"
make || exit 1
(cd ../memopt && make) || echo "../memopt not built: no three-kernel reference"
bash sweep.sh
