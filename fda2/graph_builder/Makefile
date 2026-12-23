# Static Vamana graph builder (BANG). Used once, to build the seed graph from the first
# 500K SIFT points. D (dims) and R (degree) are compile-time constants in src/vamana.h
# and must match the values in ../baseline_src/vamana.h (D=128, R=64 for SIFT).
ARCH ?=
STATIC_CXX ?= 1
FLAGS := -O3 -std=c++17 $(if $(ARCH),-arch=$(ARCH)) $(if $(filter 1,$(STATIC_CXX)),-Xcompiler -static-libstdc++)

compile:
	mkdir -p bin
	nvcc $(FLAGS) src/vamana.cu -o bin/vamana

clean:
	rm -rf bin

.PHONY: compile clean
