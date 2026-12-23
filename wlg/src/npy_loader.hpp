#pragma once
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <algorithm>

class NpyLoader {
private:
    static uint16_t read_u16(std::ifstream& in) {
        uint8_t b[2];
        in.read(reinterpret_cast<char*>(b), 2);
        if (!in) throw std::runtime_error("Failed reading uint16");
        return b[0] | (b[1] << 8);
    }

    static uint32_t read_u32(std::ifstream& in) {
        uint8_t b[4];
        in.read(reinterpret_cast<char*>(b), 4);
        if (!in) throw std::runtime_error("Failed reading uint32");
        return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24);
    }

    static std::string read_header(std::ifstream& in) {
        char magic[6];
        in.read(magic, 6);
        if (std::memcmp(magic, "\x93NUMPY", 6) != 0)
            throw std::runtime_error("Invalid NPY file");

        uint8_t major = in.get();
        uint8_t minor = in.get();

        if (!in) throw std::runtime_error("Failed reading version");

        size_t header_len;
        if (major == 1) {
            header_len = read_u16(in);
        } else if (major == 2 || major == 3) {
            header_len = read_u32(in);
        } else {
            throw std::runtime_error("Unsupported NPY version");
        }

        std::string header(header_len, ' ');
        in.read(&header[0], header_len);
        if (!in) throw std::runtime_error("Failed reading header");

        return header;
    }

    static std::pair<size_t, size_t> parse_shape_2d(const std::string& header) {
        auto pos = header.find("'shape':");
        if (pos == std::string::npos)
            throw std::runtime_error("Shape not found");

        auto start = header.find('(', pos);
        auto end = header.find(')', start);
        if (start == std::string::npos || end == std::string::npos)
            throw std::runtime_error("Malformed shape");

        std::string shape_str = header.substr(start + 1, end - start - 1);

        auto comma = shape_str.find(',');
        if (comma == std::string::npos)
            throw std::runtime_error("Expected 2D shape");

        size_t rows = std::stoull(shape_str.substr(0, comma));
        size_t cols = std::stoull(shape_str.substr(comma + 1));

        return {rows, cols};
    }

    static bool parse_fortran(const std::string& header) {
        auto pos = header.find("'fortran_order':");
        if (pos == std::string::npos)
            throw std::runtime_error("fortran_order not found");

        auto val = header.substr(pos, 40);
        return val.find("True") != std::string::npos;
    }

    static std::string parse_descr(const std::string& header) {
        auto pos = header.find("'descr':");
        if (pos == std::string::npos)
            throw std::runtime_error("descr not found");

        auto start = header.find('\'', pos + 8);
        auto end = header.find('\'', start + 1);

        return header.substr(start + 1, end - start - 1);
    }

    template<typename T>
    static void read_data(std::ifstream& in, std::vector<T>& data, size_t count) {
        in.read(reinterpret_cast<char*>(data.data()), count * sizeof(T));
        if (!in) throw std::runtime_error("Failed reading data");
    }

    template<typename T>
    static void transpose_if_fortran(std::vector<T>& data, size_t rows, size_t cols) {
        std::vector<T> tmp(data.size());
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                tmp[r * cols + c] = data[c * rows + r];
        data.swap(tmp);
    }

public:
    static void load(const std::string& filename,
                     std::vector<float>& data,
                     size_t& rows,
                     size_t& cols) {

        std::ifstream in(filename, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open file");

        std::string header = read_header(in);

        auto shape = parse_shape_2d(header);
        rows = shape.first;
        cols = shape.second;

        bool fortran = parse_fortran(header);
        std::string descr = parse_descr(header);

        if (descr != "<f4")
            throw std::runtime_error("Only little-endian float32 supported");

        size_t count = rows * cols;
        data.resize(count);

        read_data(in, data, count);

        if (fortran)
            transpose_if_fortran(data, rows, cols);
    }

    static void load_u8(const std::string& filename,
                        std::vector<uint8_t>& data,
                        size_t& rows,
                        size_t& cols) {

        std::ifstream in(filename, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open file");

        std::string header = read_header(in);

        auto shape = parse_shape_2d(header);
        rows = shape.first;
        cols = shape.second;

        bool fortran = parse_fortran(header);
        std::string descr = parse_descr(header);

        if (descr != "|u1" && descr != "<u1")
            throw std::runtime_error("Only uint8 supported");

        size_t count = rows * cols;
        data.resize(count);

        read_data(in, data, count);

        if (fortran)
            transpose_if_fortran(data, rows, cols);
    }
};