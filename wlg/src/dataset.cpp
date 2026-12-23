#include "dataset.hpp"
#include <hdf5.h>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <sstream>
#include <iomanip>

namespace fs = std::filesystem;

static const std::string YANDEX = "https://storage.yandexcloud.net/yandex-research/ann-datasets";
static const std::string MSFT   = "https://comp21storage.blob.core.windows.net/publiccontainer/comp21";
static const std::string SIFT   = "ftp://ftp.irisa.fr/local/texmex/corpus";

const std::unordered_map<std::string, DatasetInfo> DATASET_REGISTRY = {
    {"wikipedia-10m", {"Wikipedia-10M", 10000000, 768, 10000, DataType::FLOAT32, "IP", DatasetType::TEXT, "Wikipedia article embeddings (10M subset)", "fbin",
        MSFT + "/wiki-cohere-35M/wikipedia_base.bin",
        MSFT + "/wiki-cohere-35M/wikipedia_query.bin",
        "", 29.0}},
    {"msmarco-10m", {"MSMARCO-10M", 10000000, 768, 10000, DataType::FLOAT32, "IP", DatasetType::TEXT, "MS MARCO passage embeddings (10M subset)", "fbin",
        "https://msmarco.z22.web.core.windows.net/msmarcowebsearch/vectors/SimANS/passage_vectors/vectors.bin",
        "https://msmarco.z22.web.core.windows.net/msmarcowebsearch/vectors/SimANS/query_vectors/vectors.bin",
        "", 29.0}},
    {"msturing-100m", {"MSTuring-100M", 100000000, 100, 10000, DataType::FLOAT32, "L2", DatasetType::TEXT, "Microsoft Turing ANNS dataset (100M)", "fbin",
        MSFT + "/MSFT-TURING-ANNS/base1b.fbin",
        MSFT + "/MSFT-TURING-ANNS/query100K.fbin",
        "", 37.5}},
    {"deep-10m", {"Deep-10M", 10000000, 96, 10000, DataType::FLOAT32, "L2", DatasetType::IMAGE, "Deep learning image descriptors (10M)", "fbin",
        YANDEX + "/DEEP/base.10M.fbin",
        YANDEX + "/DEEP/query.public.10K.fbin",
        "", 3.6}},
    {"deep-100m", {"Deep-100M", 100000000, 96, 10000, DataType::FLOAT32, "L2", DatasetType::IMAGE, "Deep learning image descriptors (100M subset from 1B)", "fbin",
        YANDEX + "/DEEP/base.1B.fbin",
        YANDEX + "/DEEP/query.public.10K.fbin",
        "", 35.8}},
    {"text2image-10m", {"Text2Image-10M", 10000000, 200, 10000, DataType::FLOAT32, "IP", DatasetType::CROSS_MODAL, "Yandex cross-modal text-to-image embeddings (10M)", "fbin",
        YANDEX + "/T2I/base.10M.fbin",
        YANDEX + "/T2I/query.public.100K.fbin",
        "", 7.5}},
    {"glove-100", {"GloVe-100-Angular", 1183514, 100, 10000, DataType::FLOAT32, "cosine", DatasetType::TEXT, "GloVe word embeddings from ANN-Benchmarks", "hdf5",
        "http://ann-benchmarks.com/glove-100-angular.hdf5", "", "", 0.5}},
    {"sift-1m", {"SIFT-1M", 1000000, 128, 10000, DataType::FLOAT32, "L2", DatasetType::IMAGE, "SIFT descriptors for testing", "fvecs",
        SIFT + "/sift.tar.gz", "", "", 0.5}},
    {"sift-100m", {"SIFT-100M", 100000000, 128, 10000, DataType::FLOAT32, "L2", DatasetType::IMAGE, "SIFT descriptors (100M)", "bvecs",
        SIFT + "/bigann_base.bvecs.gz", "", "", 12.8}},

};

std::string DatasetLoader::get_dataset_dir(const std::string& dataset_name) {
    std::string name = dataset_name;
    // Lowercase and replace '-' with '_'
    for (char &c : name) {
        c = std::tolower(c);
        if (c == '-') c = '_';
    }
    fs::path p = fs::path(data_dir_) / name;
    return p.string();
}

void DatasetLoader::load_fvecs(const std::string& filename, size_t max_vectors, std::vector<float>& out_vectors, size_t& dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    uint32_t d;
    file.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    dim = d;

    file.seekg(0, std::ios::end);
    size_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    size_t num_vectors = file_size / (4 + dim * 4);
    if (max_vectors > 0) {
        num_vectors = std::min(num_vectors, max_vectors);
    }

    out_vectors.resize(num_vectors * dim);
    for (size_t i = 0; i < num_vectors; ++i) {
        file.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
        if (d != dim) {
            throw std::runtime_error("Dimension mismatch in fvecs file");
        }
        file.read(reinterpret_cast<char*>(out_vectors.data() + i * dim), dim * sizeof(float));
    }
}

void DatasetLoader::load_bvecs(const std::string& filename, size_t max_vectors, std::vector<uint8_t>& out_vectors, size_t& dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    uint32_t d;
    file.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    dim = d;

    file.seekg(0, std::ios::end);
    size_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    size_t num_vectors = file_size / (4 + dim);
    if (max_vectors > 0) {
        num_vectors = std::min(num_vectors, max_vectors);
    }

    out_vectors.resize(num_vectors * dim);
    for (size_t i = 0; i < num_vectors; ++i) {
        file.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(out_vectors.data() + i * dim), dim);
    }
}

void DatasetLoader::load_fbin(const std::string& filename, size_t max_vectors, std::vector<float>& out_vectors, size_t& dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    uint32_t num_vectors;
    uint32_t d;
    file.read(reinterpret_cast<char*>(&num_vectors), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    dim = d;

    if (max_vectors > 0) {
        num_vectors = std::min((size_t)num_vectors, max_vectors);
    }

    out_vectors.resize(num_vectors * dim);
    file.read(reinterpret_cast<char*>(out_vectors.data()), num_vectors * dim * sizeof(float));
}

void DatasetLoader::load_u8bin(const std::string& filename, size_t max_vectors, std::vector<uint8_t>& out_vectors, size_t& dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    uint32_t num_vectors;
    uint32_t d;
    file.read(reinterpret_cast<char*>(&num_vectors), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    dim = d;

    if (max_vectors > 0) {
        num_vectors = std::min((size_t)num_vectors, max_vectors);
    }

    out_vectors.resize(num_vectors * dim);
    file.read(reinterpret_cast<char*>(out_vectors.data()), num_vectors * dim);
}

void DatasetLoader::load_ibin(const std::string& filename, std::vector<int32_t>& out_vectors, size_t& dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    uint32_t num_queries;
    uint32_t k;
    file.read(reinterpret_cast<char*>(&num_queries), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&k), sizeof(uint32_t));
    dim = k;

    out_vectors.resize(num_queries * k);
    file.read(reinterpret_cast<char*>(out_vectors.data()), num_queries * k * sizeof(int32_t));
} 

// Load vectors from an HDF5 file (float32). Uses "train" for base files and "test" for query files.
// Open the HDF5 file (read‑only)
#include <hdf5.h>

void DatasetLoader::load_hdf5(const std::string& filename,
                             size_t max_vectors,
                             std::vector<float>& out_vectors,
                             size_t& dim) {
    // Determine which dataset to read: "train" for base files, "test" for query files.
    const char* dataset_name = nullptr;
    std::string file_path = filename; // mutable copy for possible modification
    if (file_path.find("/base.") != std::string::npos) {
        dataset_name = "train";
    } else if (file_path.find("/query.") != std::string::npos) {
        dataset_name = "test";
        // Queries are stored in the same HDF5 file as base vectors.
        // Replace `the "query" part with "base" to open the correct file.
        size_t pos = file_path.find("/query.");
        file_path.replace(pos, 7, "/base.");
    } else {
        dataset_name = "vectors";
    }

    // Open the HDF5 file (read‑only)
    hid_t file_id = H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
        throw std::runtime_error("Could not open HDF5 file: " + file_path);
    }
    // Open the chosen dataset within the file
    hid_t dset_id = H5Dopen2(file_id, dataset_name, H5P_DEFAULT);
    if (dset_id < 0) {
        H5Fclose(file_id);
        throw std::runtime_error(std::string("Dataset '") + dataset_name + "' not found in " + file_path);
    }
    hid_t space_id = H5Dget_space(dset_id);
    int ndims = H5Sget_simple_extent_ndims(space_id);
    if (ndims != 2) {
        H5Dclose(dset_id);
        H5Fclose(file_id);
        throw std::runtime_error("HDF5 dataset does not have 2 dimensions");
    }
    hsize_t dims[2];
    H5Sget_simple_extent_dims(space_id, dims, nullptr);
    size_t num_vectors = static_cast<size_t>(dims[0]);
    dim = static_cast<size_t>(dims[1]);
    if (max_vectors > 0 && max_vectors < num_vectors) {
        num_vectors = max_vectors;
    }
    out_vectors.resize(num_vectors * dim);
    hsize_t count[2] = {num_vectors, dim};
    hid_t memspace = H5Screate_simple(2, count, nullptr);
    herr_t status = H5Dread(dset_id, H5T_NATIVE_FLOAT, memspace, space_id, H5P_DEFAULT, out_vectors.data());
    H5Sclose(memspace);
    H5Sclose(space_id);
    H5Dclose(dset_id);
    H5Fclose(file_id);
    if (status < 0) {
        throw std::runtime_error("Failed to read HDF5 dataset from " + file_path);
    }
}

bool DatasetLoader::fetch(const std::string& url, const std::string& dest) {
    if (fs::exists(dest)) { std::cout << "  Exists: " << dest << "\n"; return true; }
    fs::create_directories(fs::path(dest).parent_path());
    std::cout << "  Downloading " << url << "\n  -> " << dest << "\n";
    std::ostringstream cmd;
    cmd << "wget -q --show-progress -O " << std::quoted(dest) << " " << std::quoted(url);
    int rc = std::system(cmd.str().c_str());
    if (rc == 0 && fs::exists(dest) && fs::file_size(dest) > 0) return true;
    std::ostringstream cmd2;
    cmd2 << "curl -fSL -o " << std::quoted(dest) << " " << std::quoted(url);
    rc = std::system(cmd2.str().c_str());
    if (rc == 0 && fs::exists(dest) && fs::file_size(dest) > 0) return true;
    fs::remove(dest);
    std::cerr << "  ERROR: download failed for " << url << "\n";
    return false;
}

bool DatasetLoader::extract_targz_sift(const std::string& archive, const std::string& dataset_dir) {
    std::cout << "  Extracting " << archive << "\n";
    std::ostringstream cmd;
    cmd << "tar -xzf " << std::quoted(archive) << " -C " << std::quoted(dataset_dir);
    if (std::system(cmd.str().c_str()) != 0) return false;
    for (const char* prefix : {"sift", "siftsmall"}) {
        fs::path inner = fs::path(dataset_dir) / prefix;
        if (!fs::exists(inner)) continue;
        std::string p = prefix;
        struct { std::string from; const char* to; } map[] = {
            {p + "_base.fvecs", "base.fvecs"},
            {p + "_query.fvecs", "query.fvecs"},
            {p + "_groundtruth.ivecs", "groundtruth.ivecs"},
            {p + "_learn.fvecs", "learn.fvecs"},
        };
        for (auto& m : map) {
            fs::path s = inner / m.from;
            fs::path dst = fs::path(dataset_dir) / m.to;
            if (fs::exists(s) && !fs::exists(dst)) fs::rename(s, dst);
        }
        fs::remove_all(inner);
        break;
    }
    fs::remove(archive);
    return true;
}

bool DatasetLoader::extract_gz(const std::string& gz_path, const std::string& out_path) {
    std::cout << "  Extracting " << gz_path << "\n";
    std::ostringstream cmd;
    cmd << "gunzip -c " << std::quoted(gz_path) << " > " << std::quoted(out_path);
    if (std::system(cmd.str().c_str()) != 0) return false;
    fs::remove(gz_path);
    return true;
}

bool DatasetLoader::download(const std::string& dataset_name) {
    auto it = DATASET_REGISTRY.find(dataset_name);
    if (it == DATASET_REGISTRY.end()) {
        std::cerr << "Unknown dataset: " << dataset_name << "\n";
        return false;
    }
    const DatasetInfo& info = it->second;
    std::string dir = get_dataset_dir(dataset_name);
    fs::create_directories(dir);
    std::string base_path = dir + "/base." + info.file_format;
    std::string query_path = dir + "/query." + info.file_format;
    std::string gt_path = dir + "/groundtruth.ibin";

    std::cout << "=== " << info.name << " (" << info.size_gb << " GB) ===\n";

    if (fs::exists(base_path) && (info.query_url.empty() || fs::exists(query_path))) {
        std::cout << "  Already present.\n";
        return true;
    }

    if (!info.base_url.empty() && info.base_url.size() >= 7 &&
        info.base_url.compare(info.base_url.size() - 7, 7, ".tar.gz") == 0) {
        std::string archive = dir + "/archive.tar.gz";
        if (!fetch(info.base_url, archive)) return false;
        return extract_targz_sift(archive, dir);
    }

    if (!info.base_url.empty() && info.base_url.size() >= 3 &&
        info.base_url.compare(info.base_url.size() - 3, 3, ".gz") == 0) {
        std::string gz = dir + "/base.gz";
        if (!fetch(info.base_url, gz)) return false;
        if (!extract_gz(gz, base_path)) return false;
    } else if (!info.base_url.empty() && !fs::exists(base_path)) {
        if (!fetch(info.base_url, base_path)) return false;
    } else if (info.base_url.empty()) {
        std::cerr << "  No base_url registered for " << dataset_name << " (parquet/hdf5 fetch not yet implemented)\n";
        return false;
    }

    if (!info.query_url.empty() && !fs::exists(query_path)) {
        if (!fetch(info.query_url, query_path)) return false;
    }
    if (!info.groundtruth_url.empty() && !fs::exists(gt_path)) {
        fetch(info.groundtruth_url, gt_path);
    }
    return true;
}

Dataset DatasetLoader::load(const std::string& dataset_name, size_t max_vectors) {
    auto it = DATASET_REGISTRY.find(dataset_name);
    if (it == DATASET_REGISTRY.end()) {
        throw std::invalid_argument("Unknown dataset: " + dataset_name);
    }

    const DatasetInfo& info = it->second;
    std::string dataset_dir = get_dataset_dir(dataset_name);
    std::string base_path = dataset_dir + "/base." + info.file_format;
    std::string query_path = dataset_dir + "/query." + info.file_format;
    std::string groundtruth_path = dataset_dir + "/groundtruth.ibin";

    if (!fs::exists(base_path) || !fs::exists(query_path)) {
        if (!info.base_url.empty()) {
            std::cout << "Files missing; attempting download...\n";
            if (!download(dataset_name)) exit(1);
        } else {
            std::cerr << "Dataset files missing and no download URL registered: " << dataset_dir << "\n";
            std::cerr << "Required: base." << info.file_format << ", query." << info.file_format << "\n";
            exit(1);
        }
    }

    Dataset dataset;
    dataset.dtype = info.dtype;
    dataset.distance_metric = info.distance_metric;

    size_t dim = 0;
    std::cout << "Loading base vectors...\n";
    if (info.file_format == "fvecs") {
        load_fvecs(base_path, max_vectors, dataset.base_vectors_float, dim);
    } else if (info.file_format == "bvecs") {
        load_bvecs(base_path, max_vectors, dataset.base_vectors_uint8, dim);
    } else if (info.file_format == "fbin") {
        load_fbin(base_path, max_vectors, dataset.base_vectors_float, dim);
    } else if (info.file_format == "u8bin") {
        load_u8bin(base_path, max_vectors, dataset.base_vectors_uint8, dim);
    } else if (info.file_format == "hdf5") {
        load_hdf5(base_path, max_vectors, dataset.base_vectors_float, dim);
        // HDF5 files store only float vectors, no uint8 version needed.
    } else {
        std::cerr << "Unsupported file format for C++ reader currently: " << info.file_format << "\n";
        exit(1);
    }

    dataset.dimensions = dim;
    dataset.num_base = (dataset.dtype == DataType::FLOAT32) ? (dataset.base_vectors_float.size() / dim) : (dataset.base_vectors_uint8.size() / dim);
    
    std::cout << "Loading query vectors...\n";
    size_t q_dim = 0;
    if (info.file_format == "fvecs") {
        load_fvecs(query_path, 0, dataset.query_vectors_float, q_dim);
    } else if (info.file_format == "bvecs") {
        load_bvecs(query_path, 0, dataset.query_vectors_uint8, q_dim);
    } else if (info.file_format == "fbin") {
        load_fbin(query_path, 0, dataset.query_vectors_float, q_dim);
    } else if (info.file_format == "u8bin") {
        load_u8bin(query_path, 0, dataset.query_vectors_uint8, q_dim);
    } else if (info.file_format == "hdf5") {
        load_hdf5(query_path, 0, dataset.query_vectors_float, q_dim);
        // No uint8 version for HDF5.
    }

    dataset.num_queries = (dataset.dtype == DataType::FLOAT32) ? (dataset.query_vectors_float.size() / dim) : (dataset.query_vectors_uint8.size() / dim);

    // We assume float, so move data to float buffers
    if (dataset.dtype != DataType::FLOAT32) { 
        std::cout << "Populating float buffers\n"; 
        dataset.base_vectors_float.resize(dataset.num_base * dim); 
        for (size_t i = 0; i < dataset.num_base; i++) { 
            for (size_t j = 0; j < dim; j++) { 
                    dataset.base_vectors_float[i*dim + j] = dataset.base_vectors_uint8[i*dim + j]; 
            } 
        } 
        dataset.query_vectors_float.resize(dataset.num_queries * dim); 
        for (size_t i = 0; i < dataset.num_queries; i++) { 
            for (size_t j = 0; j < dim; j++) {
                    dataset.query_vectors_float[i*dim + j] = dataset.query_vectors_uint8[i*dim + j];
            }
        }

        dataset.base_vectors_uint8 = std::vector<uint8_t>();
        dataset.query_vectors_uint8 = std::vector<uint8_t>();
    }


    if (fs::exists(groundtruth_path)) {
        size_t k = 0;
        load_ibin(groundtruth_path, dataset.groundtruth, k);
    }

    return dataset;
}
