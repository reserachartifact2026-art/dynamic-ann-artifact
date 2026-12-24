# Makefile for the shared v11 workload drivers.
#
# v11_loader.hpp is header-only (no deps). The GrAND-CAGRA driver links the
# prebuilt libgrand_cagra.so, which is compiled against the cuvs_bench conda
# env's libstdc++ — so we must build with that env's g++ and rpath its lib.

# ---- paths (override on the command line if they move) ----
GC_DIR   ?= /tmp/grand_cagra
# ENV_DIR: the conda env used to build the cuVS benchmarks (default: the active env)
ENV_DIR  ?= $(CONDA_PREFIX)
CXX_GC   ?= $(ENV_DIR)/bin/x86_64-conda-linux-gnu-g++
CXX      ?= g++

CXXFLAGS := -O2 -std=c++17 -fopenmp
GC_INC   := -I$(GC_DIR) -I.
GC_LINK  := -L$(GC_DIR) -lgrand_cagra -lpthread -ldl -Wl,-rpath,$(ENV_DIR)/lib -Wl,-rpath,$(GC_DIR)

.PHONY: all clean selftest grand_cagra debug

all: v11_selftest grand_cagra_v11_driver

# Standalone parser/GT self-test (plain g++, no grand_cagra).
v11_selftest: v11_selftest.cpp v11_loader.hpp
	$(CXX) $(CXXFLAGS) v11_selftest.cpp -o v11_selftest

# GrAND-CAGRA driver — must use the conda-env g++ for GLIBCXX compatibility.
grand_cagra_v11_driver: grand_cagra_v11_driver.cpp v11_loader.hpp
	$(CXX_GC) -O2 -std=c++17 $(GC_INC) grand_cagra_v11_driver.cpp $(GC_LINK) -o grand_cagra_v11_driver

selftest: v11_selftest
grand_cagra: grand_cagra_v11_driver

clean:
	rm -f v11_selftest grand_cagra_v11_driver

# ---- DEBUG builds (-O2 -ggdb3): for debugging only, do NOT use for results ----
grand_cagra_v11_driver_debug: grand_cagra_v11_driver.cpp v11_loader.hpp
	$(CXX_GC) -O2 -ggdb3 -std=c++17 $(GC_INC) grand_cagra_v11_driver.cpp $(GC_LINK) -o grand_cagra_v11_driver_debug

grand_cagra_v11_driver_u8_debug: grand_cagra_v11_driver.cpp v11_loader.hpp
	$(CXX_GC) -O2 -ggdb3 -std=c++17 -DFB_DT=uint8_t $(GC_INC) grand_cagra_v11_driver.cpp $(GC_LINK) -o grand_cagra_v11_driver_u8_debug

debug: grand_cagra_v11_driver_debug grand_cagra_v11_driver_u8_debug
