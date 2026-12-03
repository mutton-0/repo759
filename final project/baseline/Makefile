# Euler: make          (CPU versions: g++ with OpenMP)
#        make bench_b  (part B CUDA kernels; module load nvidia/cuda first)
CXX ?= g++
FLAGS = -O3 -std=c++17 -fopenmp -Wall
ARCH ?= sm_89
NVCC ?= nvcc
# -include: PartB/naive.cu uses CUDART_INF_F without including math_constants.h
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH) -include math_constants.h -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3
B = ../PartB

CPU = bench.cpp attention_cpu.cpp attention_cpu_blocked.cpp
bench: $(CPU) attention_cpu.h
	$(CXX) $(FLAGS) $(CPU) -o bench

bench_b: bench_b.cu $(B)/naive.cu $(B)/tiled.cu $(B)/attention_b.cuh
	$(NVCC) $(NVFLAGS) bench_b.cu $(B)/naive.cu $(B)/tiled.cu -o bench_b

clean:
	rm -f bench bench_b

.PHONY: clean
