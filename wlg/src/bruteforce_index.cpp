#include "anns_index_interface.h"
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <unordered_map>
#include <map>

template <typename T = float>
class BruteForceIndex : public IAnnsIndex<T> {
public:
    BruteForceIndex(uint32_t dimensions, const std::string& metric) 
        : dimensions_(dimensions), metric_(metric) {}

    void Init() override {}

    bool BuildIndex(const T* BaseVectors, uint32_t uNumBaseVectors, uint32_t uDim) override {
        // Build is optional for bruteforce
        return true;
    }

    bool SetSearchParams(typename IAnnsIndex<T>::SearchParams params) override {
        k_ = params.uRecall;
        return true;
    }

    void BatchedInsert(const T* InsertVectors, const uint64_t* uIDs, uint32_t uBatchSize) override {
        // printf("Insert called\n");
        for (uint32_t i = 0; i < uBatchSize; ++i) {
            std::vector<T> vec(InsertVectors + i * dimensions_, InsertVectors + (i + 1) * dimensions_);
            vectors_[uIDs[i]] = vec;
        }
    }

    void BatchedDelete(const uint64_t* uIDs, uint32_t uBatchSize) override {
        // printf("Delete called\n");
        for (uint32_t i = 0; i < uBatchSize; ++i) {
            vectors_.erase(uIDs[i]);
        }
    }

    void BatchedSearch(const T* SearchVectors, uint32_t uBatchSize, uint32_t* uNeighbors, float* fDistances) override {
        // printf("Search called\n");
        uint32_t k = k_; // FeshANN interface lacks explicit k param on search, assuming default top-10
        for (uint32_t i = 0; i < uBatchSize; ++i) {
            const T* query = SearchVectors + i * dimensions_;
            
            std::vector<std::pair<float, uint64_t>> dists;
            for (const auto& kv : vectors_) {
                float dist = 0.0f;
                if (metric_ == "L2") {
                    for (uint32_t d = 0; d < dimensions_; ++d) {
                        float diff = kv.second[d] - query[d];
                        dist += diff * diff;
                    }
                } else if (metric_ == "IP") {
                    for (uint32_t d = 0; d < dimensions_; ++d) {
                        dist += kv.second[d] * query[d];
                    }
                    dist = -dist; // Negative so ascending sort finds max IP
                } else if (metric_ == "cosine") {
                    float n1 = 0.0f, n2 = 0.0f;
                    for (uint32_t d = 0; d < dimensions_; ++d) {
                        dist += kv.second[d] * query[d];
                        n1 += kv.second[d] * kv.second[d];
                        n2 += query[d] * query[d];
                    }
                    dist = 1.0f - (dist / (std::max(std::sqrt(n1), 1e-10f) * std::max(std::sqrt(n2), 1e-10f)));
                } else {
                    // Fallback to L2
                    for (uint32_t d = 0; d < dimensions_; ++d) {
                        float diff = kv.second[d] - query[d];
                        dist += diff * diff;
                    }
                }
                dists.push_back({dist, kv.first});
            }

            std::sort(dists.begin(), dists.end());

            for (uint32_t j = 0; j < k; ++j) {
                if (j < dists.size()) {
                    uNeighbors[i * k + j] = (uint32_t)dists[j].second;
                    fDistances[i * k + j] = dists[j].first;
                } else {
                    uNeighbors[i * k + j] = (uint32_t)-1;
                    fDistances[i * k + j] = 1e30f;
                }
            }
        }
    }

    void Cleanup() override {}

private:
    uint32_t dimensions_;
    uint32_t k_ = 10;
    std::string metric_;
    std::unordered_map<uint64_t, std::vector<T>> vectors_;
};

extern "C" {
    IAnnsIndex<float>* create_index(uint32_t dimensions, const char* metric, const char* config) {
        return new BruteForceIndex<float>(dimensions, metric);
    }

    void destroy_index(IAnnsIndex<float>* index) {
        delete index;
    }
}
