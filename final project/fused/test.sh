#!/usr/bin/env bash
# Correctness of every version on awkward shapes (run after make, on a GPU
# node):  bash test.sh
# Shapes are "Nk d [Nq]": sizes that are not multiples of the tile, chunk or
# block sizes, a single query row, d not a multiple of 4, d larger than a
# block, and Nk at and past the shared-memory limit of f1. Every run is
# checked against the double-precision CPU reference in main.cu (limit
# 1e-4). A version without a kernel for a shape is reported as "skip".
shapes=(
  "33 17 3"      # the small odd shape of ../PartB
  "1 64 1"       # one key
  "31 96 1"
  "32 32"
  "100 128 5"
  "257 32"
  "513 100 3"    # d not a multiple of 32: f3 skips
  "300 300"      # d > 256: blocks of 320 threads in f1 and f2
  "1000 64"
  "1001 64 7"
  "4097 64 2"
  "4096 64 129"  # last block of f3 partly empty
  "2048 128"
  "24992 64 1"   # the largest Nk of f1 if a block can get 99 KB
  "25000 64 2"   # past that: f1 skips
  "65536 64 1"
)
pass=0; fail=0; skip=0
for shape in "${shapes[@]}"; do
  for v in $(./fused list); do
    out=$(./fused "$v" $shape 2>&1)
    code=$?
    if [ $code -eq 0 ]; then
      pass=$((pass + 1))
      echo "pass  $v ($shape)  $(echo "$out" | grep '^max_err')"
    elif [ $code -eq 3 ]; then
      skip=$((skip + 1))
      echo "skip  $v ($shape)"
    else
      fail=$((fail + 1))
      echo "FAIL  $v ($shape)  exit $code  $(echo "$out" | tail -n 2 | tr '\n' ' ')"
    fi
  done
done
echo "test summary: $pass pass, $fail fail, $skip skip"
[ $fail -eq 0 ]
