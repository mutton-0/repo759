#!/usr/bin/env bash
# The same measurements on a machine with an NVIDIA GPU and no Slurm:
#   bash run_local.sh 2>&1 | tee results/<name>.txt
# Needs nvcc and nvidia-smi on PATH. The GPU architecture is taken from
# nvidia-smi (e.g. compute capability 8.9 -> sm_89); set ARCH=sm_xx to
# override. ../memopt (the three-kernel reference of part C) is built too
# if this folder sits inside the team repo; without it only the fused
# versions run. Numbers from this machine and from Euler are different
# GPUs: compare ratios inside one output, not milliseconds across outputs.
cd "$(dirname "$0")"
if [ -z "$ARCH" ]; then
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
  ARCH=sm_$(echo "$cap" | tr -d '. ')
fi
echo "## machine"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version \
  --format=csv,noheader
nvcc --version | tail -n 2
echo "arch $ARCH"
make ARCH="$ARCH" || exit 1
# Windows (Git Bash + MSVC): ../memopt/Makefile passes gcc flags to the host
# compiler, which cl turns into /Wall; give it the MSVC equivalent (host
# code only, the kernels are compiled the same way)
memopt_flags=()
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    memopt_flags=("FLAGS=-O3 -std=c++17 -arch=$ARCH -lineinfo -Xcompiler /O2 -Xcompiler /W3 -Xptxas -O3") ;;
esac
if [ -d ../memopt ]; then
  (cd ../memopt && make ARCH="$ARCH" "${memopt_flags[@]}") || echo "../memopt not built"
else
  echo "../memopt not found: no three-kernel reference"
fi
bash sweep.sh
