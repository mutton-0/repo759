#!/usr/bin/env bash
# Checks every version against PyTorch with ../baseline/torch_ref.py:
#   bash torch_check.sh [python]      (default python3, needs torch + numpy)
# For each version and shape, ./fused --dump writes Q, K, V and its O, and
# torch_ref.py recomputes O in fp32 (matmul + softmax, and sdpa) and prints
# the max abs difference (limit 1e-4). Run after make. Same shapes as
# ../memopt/torch_check.sh.
PY=${1:-python3}
dir=$(mktemp -d)
for shape in "1024 64" "1000 128" "16384 64 1" "1001 64 7"; do
  for v in $(./fused list); do
    ./fused "$v" $shape --dump "$dir" > /dev/null
    code=$?
    if [ $code -eq 3 ]; then echo "$v ($shape): skip"; continue; fi
    [ $code -eq 0 ] || echo "$v ($shape): FAIL"
    "$PY" ../baseline/torch_ref.py "$dir" $shape --reps 1 |
      grep -E '^(version|max_err)' | paste - - |
      awk -v v="$v" -v s="$shape" '{ print v, "(" s "):", $2, $(NF-1), $NF }'
  done
done
rm -r "$dir"
