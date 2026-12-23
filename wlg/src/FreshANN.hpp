template<typename T>
class FreshANNS
{
    void* m_pImpl;

    public:
    FreshANNS();
    virtual ~FreshANNS();

    typedef struct _SearchParams
    {
        uint32_t uRecall;
        // will add more

    } SearchParams;

    void Init();

    // Build index from base vectors. Returns true if successful.
    // Invoking build is options. Workload Generator could choose to build index incrementally via insert API instead of bulk build.
    bool BuildIndex(const T* BaseVectors, uint32_t uNumBaseVectors, uint32_t uDim);

    // Will be invoked before search operations
    bool SetSearchParams(SearchParams params);

    void BatchedSearch(const T* SearchVectors, uint32_t uBatchSize, uint32_t* uNeighbors, float* fDistances); 

    void BatchedInsert(const T* InsertVectors, const uint64_t* uIDs, uint32_t uBatchSize);

    void BatchedDelete(const uint64_t* uIDs, uint32_t uBatchSize);

    void Cleanup();
 

};

template class FreshANNS<float>;
// More data types can be instantiated as needed
//template class FreshANNS<uint8_t>;
//template class FreshANNS<int8_t>;