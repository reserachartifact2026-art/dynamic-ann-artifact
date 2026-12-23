CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -march=native -fopenmp

# HDF5 is used only to read the GloVe .hdf5 file. Point HDF5_DIR at any install that has
# include/hdf5.h and lib/libhdf5.so (default: the active conda environment, e.g. after
# `conda install -c conda-forge hdf5`).
HDF5_DIR ?= $(CONDA_PREFIX)
HDF5 = -I$(HDF5_DIR)/include -L$(HDF5_DIR)/lib -Wl,-rpath,$(HDF5_DIR)/lib -lhdf5

# Workload generator (CPU ground truth, OpenMP).
build:
	$(CXX) $(CXXFLAGS) src/dataset.cpp src/ground_truth.cpp src/workload_generator.cpp src/main.cpp -o workload_generator $(HDF5)

# Recomputes ground truth for a dataset's query set and compares it with a reference GT file.
verify:
	$(CXX) $(CXXFLAGS) src/dataset.cpp src/ground_truth.cpp src/verify.cpp -o verify $(HDF5)

# Optional: generic runner that replays a .json workload against any index plugin implementing
# IAnnsIndex (src/anns_index_interface.h), plus a brute-force reference plugin.
benchmark:
	$(CXX) $(CXXFLAGS) src/benchmark_runner.cpp -o anns_benchmark -ldl

sample_index:
	$(CXX) $(CXXFLAGS) -fPIC -shared src/bruteforce_index.cpp -o bruteforce_index.so

clean:
	rm -f workload_generator verify anns_benchmark bruteforce_index.so

.PHONY: build verify benchmark sample_index clean
