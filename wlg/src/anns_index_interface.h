#pragma once
#include <cstdint>

template <typename T = float>
class IAnnsIndex {
public:
    typedef struct _SearchParams
    {
        uint32_t uRecall;
        // will add more
    } SearchParams;

    virtual ~IAnnsIndex() = default;
    
    virtual void Init() = 0;
    virtual bool BuildIndex(const T* BaseVectors, uint32_t uNumBaseVectors, uint32_t uDim) = 0;
    virtual bool SetSearchParams(SearchParams params) = 0;
    virtual void BatchedInsert(const T* InsertVectors, const uint64_t* uIDs, uint32_t uBatchSize) = 0;
    virtual void BatchedDelete(const uint64_t* uIDs, uint32_t uBatchSize) = 0;
    virtual void BatchedSearch(const T* SearchVectors, uint32_t uBatchSize, uint32_t* uNeighbors, float* fDistances) = 0;
    virtual void Cleanup() = 0;
};

#ifdef __cplusplus
extern "C" {
#endif

// Plugin factory API for float index
IAnnsIndex<float>* create_index(uint32_t dimensions, const char* metric, const char* config);
void destroy_index(IAnnsIndex<float>* index);

#ifdef __cplusplus
}
#endif
