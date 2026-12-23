#pragma once
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <iostream>

/**
 * Very basic JSON parser for the ANNS workload format.
 * Avoids external dependencies by handling only what we need.
 */
class SimpleJson {
public:
    struct Operation {
        std::string type;
        uint32_t step;
        std::vector<uint32_t> vector_ids;
        uint32_t query_ids_start;
        uint32_t query_ids_end;
        uint32_t num_queries;
        uint32_t k;
        uint32_t active_count;
    };

    struct GroundTruth {
        uint32_t query_id;
        std::vector<uint32_t> neighbor_ids;
        std::vector<float> distances;
    };

    struct SearchResult {
        uint32_t timestamp;
        std::vector<GroundTruth> ground_truth;
    };

    std::string dataset;
    std::string workload_mode;
    uint32_t dimensions;
    uint32_t k_config;

    std::vector<Operation> operations;
    std::vector<SearchResult> search_results;

    static SimpleJson parse(const std::string& filename) {
        SimpleJson sj;
        std::ifstream in(filename);
        if (!in.is_open()) throw std::runtime_error("Could not open workload file: " + filename);

        std::stringstream ss;
        ss << in.rdbuf();
        std::string content = ss.str();

        sj.dataset = extract_string(content, "\"dataset\":");
        sj.workload_mode = extract_string(content, "\"workload_mode\":");
        sj.dimensions = extract_uint(content, "\"dimension\":");
        sj.k_config = extract_uint(content, "\"k\":");

        // Parse operations
        size_t ops_pos = content.find("\"operations\": [");
        if (ops_pos != std::string::npos) {
            size_t end_ops = find_closing_bracket(content, ops_pos + 14);
            std::string ops_str = content.substr(ops_pos + 14, end_ops - (ops_pos + 14));
            
            size_t pos = 0;
            while ((pos = ops_str.find('{', pos)) != std::string::npos) {
                size_t end_obj = find_closing_brace(ops_str, pos);
                std::string obj = ops_str.substr(pos, end_obj - pos + 1);
                
                Operation op;
                op.type = extract_string(obj, "\"op_type\":");
                op.step = extract_uint(obj, "\"step\":");
                
                if (op.type == "search") {
                    op.query_ids_start = extract_uint(obj, "\"query_ids_start\":");
                    op.query_ids_end = extract_uint(obj, "\"query_ids_end\":");
                    op.num_queries = extract_uint(obj, "\"num_queries\":");
                    op.k = extract_uint(obj, "\"k\":");
                    op.active_count = extract_uint(obj, "\"active_count\":");
                } else {
                    op.vector_ids = extract_uint_list(obj, "\"vector_ids\":");
                }
                sj.operations.push_back(op);
                pos = end_obj + 1;
            }
        }

        // Parse search results
        size_t sr_pos = content.find("\"search_results\": [");
        if (sr_pos != std::string::npos) {
            size_t end_sr = find_closing_bracket(content, sr_pos + 18);
            std::string sr_str = content.substr(sr_pos + 18, end_sr - (sr_pos + 18));

            size_t pos = 0;
            while ((pos = sr_str.find('{', pos)) != std::string::npos) {
                size_t end_obj = find_closing_brace(sr_str, pos);
                std::string obj = sr_str.substr(pos, end_obj - pos + 1);

                SearchResult res;
                res.timestamp = extract_uint(obj, "\"timestamp\":");
                
                size_t gt_pos = obj.find("\"ground_truth\": [");
                if (gt_pos != std::string::npos) {
                    size_t end_gt = find_closing_bracket(obj, gt_pos + 16);
                    std::string gt_str = obj.substr(gt_pos + 16, end_gt - (gt_pos + 16));
                    
                    size_t p = 0;
                    while ((p = gt_str.find('{', p)) != std::string::npos) {
                        size_t e = find_closing_brace(gt_str, p);
                        std::string g_obj = gt_str.substr(p, e - p + 1);
                        
                        GroundTruth gt;
                        gt.query_id = extract_uint(g_obj, "\"query_id\":");
                        gt.neighbor_ids = extract_uint_list(g_obj, "\"neighbor_ids\":");
                        gt.distances = extract_float_list(g_obj, "\"distances\":");
                        res.ground_truth.push_back(gt);
                        p = e + 1;
                    }
                }
                sj.search_results.push_back(res);
                pos = end_obj + 1;
            }
        }

        return sj;
    }

private:
    static std::string extract_string(const std::string& s, const std::string& key) {
        size_t pos = s.find(key);
        if (pos == std::string::npos) return "";
        size_t start = s.find('"', pos + key.length());
        size_t end = s.find('"', start + 1);
        return s.substr(start + 1, end - start - 1);
    }

    static uint32_t extract_uint(const std::string& s, const std::string& key) {
        size_t pos = s.find(key);
        if (pos == std::string::npos) return 0;
        size_t start = pos + key.length();
        while (start < s.length() && !std::isdigit(s[start])) start++;
        size_t end = start;
        while (end < s.length() && std::isdigit(s[end])) end++;
        if (start >= end) return 0;
        return std::stoul(s.substr(start, end - start));
    }

    static std::vector<uint32_t> extract_uint_list(const std::string& s, const std::string& key) {
        std::vector<uint32_t> res;
        size_t pos = s.find(key);
        if (pos == std::string::npos) return res;
        size_t start = s.find('[', pos);
        size_t end = find_closing_bracket(s, start);
        std::string list = s.substr(start + 1, end - start - 1);
        
        std::replace(list.begin(), list.end(), ',', ' ');
        std::stringstream ss(list);
        uint32_t val;
        while (ss >> val) res.push_back(val);
        return res;
    }

    static std::vector<float> extract_float_list(const std::string& s, const std::string& key) {
        std::vector<float> res;
        size_t pos = s.find(key);
        if (pos == std::string::npos) return res;
        size_t start = s.find('[', pos);
        size_t end = find_closing_bracket(s, start);
        std::string list = s.substr(start + 1, end - start - 1);
        
        std::replace(list.begin(), list.end(), ',', ' ');
        std::stringstream ss(list);
        float val;
        while (ss >> val) res.push_back(val);
        return res;
    }

    static size_t find_closing_bracket(const std::string& s, size_t pos) {
        int count = 1;
        for (size_t i = pos + 1; i < s.length(); ++i) {
            if (s[i] == '[') count++;
            else if (s[i] == ']') count--;
            if (count == 0) return i;
        }
        return std::string::npos;
    }

    static size_t find_closing_brace(const std::string& s, size_t pos) {
        int count = 1;
        for (size_t i = pos + 1; i < s.length(); ++i) {
            if (s[i] == '{') count++;
            else if (s[i] == '}') count--;
            if (count == 0) return i;
        }
        return std::string::npos;
    }
};
