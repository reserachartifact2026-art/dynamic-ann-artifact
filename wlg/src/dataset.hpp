#pragma once

#include <string>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <optional>
#include <stdexcept>
#include <iostream>

namespace std {
    template <>
    struct hash<pair<string, string>> {
        size_t operator()(const pair<string, string>& p) const {
            return hash<string>()(p.first) ^ (hash<string>()(p.second) << 1);
        }
    };
}

enum class DatasetType {
    TEXT,
    IMAGE,
    CROSS_MODAL,
    GENERIC
};

enum class DataType {
    FLOAT32,
    UINT8,
    INT32
};

struct DatasetInfo {
    std::string name;
    size_t num_vectors;
    size_t dimensions;
    size_t num_queries;
    DataType dtype;
    std::string distance_metric;
    DatasetType dataset_type;
    std::string description;
    std::string file_format;
    std::string base_url;
    std::string query_url;
    std::string groundtruth_url;
    double size_gb;
};

// Global registry of datasets
extern const std::unordered_map<std::string, DatasetInfo> DATASET_REGISTRY;

// Structure to hold loaded dataset arrays
struct Dataset {
    std::vector<float> base_vectors_float;
    std::vector<uint8_t> base_vectors_uint8;
    
    std::vector<float> query_vectors_float;
    std::vector<uint8_t> query_vectors_uint8;

    std::vector<int32_t> groundtruth;

    size_t dimensions;
    size_t num_queries;
    size_t num_base;
    DataType dtype;
    std::string distance_metric;
};

class DatasetLoader {
public:
    DatasetLoader(const std::string& data_dir = "./data") : data_dir_(data_dir) {}

    // Load base and query vectors limit to max_vectors. Downloads if missing
    // and the registry entry has URLs.
    Dataset load(const std::string& dataset_name, size_t max_vectors = 0);

    // Download base + query (+ groundtruth if URL set). Returns true on success.
    // Handles tar.gz (SIFT) and .gz archives. Skips work if files already exist.
    bool download(const std::string& dataset_name);

private:
    std::string data_dir_;

    std::string get_dataset_dir(const std::string& dataset_name);

    bool fetch(const std::string& url, const std::string& dest);
    bool extract_targz_sift(const std::string& archive, const std::string& dataset_dir);
    bool extract_gz(const std::string& gz_path, const std::string& out_path);

    void load_fvecs(const std::string& filename, size_t max_vectors, std::vector<float>& out_vectors, size_t& dim);
    void load_bvecs(const std::string& filename, size_t max_vectors, std::vector<uint8_t>& out_vectors, size_t& dim);
    void load_fbin(const std::string& filename, size_t max_vectors, std::vector<float>& out_vectors, size_t& dim);
    void load_u8bin(const std::string& filename, size_t max_vectors, std::vector<uint8_t>& out_vectors, size_t& dim);
    void load_ibin(const std::string& filename, std::vector<int32_t>& out_vectors, size_t& dim);
    // Load vectors from an HDF5 file (float32). Assumes dataset named "vectors" or as configured.
    void load_hdf5(const std::string& filename, size_t max_vectors, std::vector<float>& out_vectors, size_t& dim);
};
