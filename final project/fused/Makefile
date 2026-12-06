# Euler (RTX 4000 Ada): make
# other GPUs:           make ARCH=sm_120
ARCH ?= sm_89
NVCC ?= nvcc
# host compiler flags: gcc on Linux, MSVC (cl) on Windows; the device code
# gets the same flags on both
ifeq ($(OS),Windows_NT)
HOSTFLAGS = -Xcompiler /O2 -Xcompiler /W3
else
HOSTFLAGS = -Xcompiler -O3 -Xcompiler -Wall
endif
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo $(HOSTFLAGS) -Xptxas -O3
SRCS = main.cu fused.cu fused_online.cu fused_tiled.cu

fused: $(SRCS) fused.cuh fused_common.cuh
	$(NVCC) $(FLAGS) $(SRCS) -o fused

clean:
	rm -f fused

.PHONY: clean
