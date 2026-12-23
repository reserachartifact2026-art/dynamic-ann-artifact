# FreshDiskANN (GPU) — Sequential Model
#
# Single unified Vamana graph; phased INSERT / DELETE / SEARCH (different
# op-types never run concurrently); reverse edges appended into per-node
# P-scratch then RobustPruned R+P -> R; in-place IP-DiskANN delete.
#
# This is GrAND-Vamana (internally "fda2"). Reuses the BANG primitives in baseline_src/ (greedy search, distances, bloom
# filter, workload parser) UNCHANGED. All sequential-model logic lives in src/.
#
# P (reverse-edge scratch slots per node) is the compile-time P_EXTRA. Override:
#   make compile P=128

# Graph vector storage type (compile-time template; see GVEC in baseline_src/vamana.h):
#   make compile                    -> float   -> bin/fda2_fresh_diskann      (default)
#   make compile STORE=uint8_t      -> uint8   -> bin/fda2_fresh_diskann_u8   (native-uint8 data, e.g. sift100m)
# Distinct output names so a float build can never be run against a uint8-layout graph.
STORE ?= float
ifeq ($(STORE),float)
OUT := bin/fda2_fresh_diskann
else ifeq ($(STORE),uint8_t)
OUT := bin/fda2_fresh_diskann_u8
else
$(error STORE must be float or uint8_t, got $(STORE))
endif

# DELIP=1 builds the IP-DiskANN delete (fda2_delete.cu) instead of the GrAND-CAGRA delete;
# output gets an _ip suffix so the two can never be mixed up.
DELIP ?= 0
ifeq ($(DELIP),1)
OUT := $(OUT)_ip
DELIP_FLAG := -DFDA2_DELETE_IP
endif

P ?= 64
# GPU architecture, e.g. make compile ARCH=sm_80 (A100), sm_86 (RTX 30xx), sm_89 (RTX 40xx).
# Empty = nvcc default (works everywhere via PTX JIT, slower first start).
ARCH ?=
# Links libstdc++ statically, so the binary also runs where the system libstdc++ is old. If linking fails
# with "cannot find -lstdc++" on your machine, build with STATIC_CXX=0.
STATIC_CXX ?= 1
DELLD ?= 128
DELK ?= 50
DELC ?= 2

NVCC_FLAGS := -O3 -std=c++17 -rdc=true \
              -DP_EXTRA=$(P) \
              -DFDA2_STORE_T=$(STORE) \
              -DDEL_LD=$(DELLD) \
              -DDEL_K=$(DELK) \
              -DDEL_C=$(DELC) \
              $(DELIP_FLAG) \
              $(if $(ARCH),-arch=$(ARCH)) \
              -Xcompiler -fopenmp \
              $(if $(filter 1,$(STATIC_CXX)),-Xcompiler -static-libstdc++) \
              --extended-lambda

SRCS := src/fda2_main.cu \
        src/fda2_executor.cu \
        src/fda2_graph.cu \
        src/fda2_insert.cu \
        src/fda2_delete.cu \
        src/fda2_delete_cagra.cu \
        src/fda2_reverse_csr.cu \
        src/fda2_search.cu \
        baseline_src/util.cu \
        baseline_src/bloomFilter.cu \
        baseline_src/greedySearch.cu \
        baseline_src/outNeighbors.cu \
        baseline_src/reverseEdge.cu \
        baseline_src/dynamic/workload.cpp

LIBS := -lpthread -lgomp

compile:
	mkdir -p bin
	nvcc $(NVCC_FLAGS) $(SRCS) $(LIBS) -o $(OUT)

compile-debug:
	mkdir -p bin
	nvcc -G -g -std=c++17 -rdc=true -DP_EXTRA=$(P) -DFDA2_STORE_T=$(STORE) \
	     -DDEL_LD=$(DELLD) -DDEL_K=$(DELK) -DDEL_C=$(DELC) $(DELIP_FLAG) $(if $(ARCH),-arch=$(ARCH)) \
	     -Xcompiler -fopenmp $(if $(filter 1,$(STATIC_CXX)),-Xcompiler -static-libstdc++) \
	     --extended-lambda \
	     $(SRCS) $(LIBS) -o $(OUT)

clean:
	rm -rf bin

.PHONY: compile compile-debug clean
