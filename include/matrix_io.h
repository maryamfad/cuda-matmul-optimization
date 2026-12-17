#pragma once

// C++ reader/writer for the project's binary matrix format
// (must stay in sync with python/matrix_io.py).
//
// Layout:
//   offset 0    4 bytes    magic "MTRX"
//   offset 4    uint32     rows
//   offset 8    uint32     cols
//   offset 12   float32 x (rows * cols), row-major
//
// Values are written as raw memory, which matches the little-endian on-disk
// format only on little-endian hosts (all x86/x64 machines).

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(sizeof(float) == 4, "float must be 32 bits");

constexpr char kMatrixMagic[4] = {'M', 'T', 'R', 'X'};

struct Matrix
{
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> data; // row-major, rows * cols values
};

inline Matrix read_matrix(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot open '" + path + "'");
    }

    char magic[4] = {};
    Matrix m;
    in.read(magic, sizeof magic);
    in.read(reinterpret_cast<char *>(&m.rows), sizeof m.rows);
    in.read(reinterpret_cast<char *>(&m.cols), sizeof m.cols);
    if (!in)
    {
        throw std::runtime_error("'" + path + "': file too short for header");
    }
    if (std::memcmp(magic, kMatrixMagic, sizeof magic) != 0)
    {
        throw std::runtime_error("'" + path + "': bad magic, not a matrix file");
    }

    m.data.resize(static_cast<size_t>(m.rows) * m.cols);
    in.read(reinterpret_cast<char *>(m.data.data()),
            static_cast<std::streamsize>(m.data.size() * sizeof(float)));
    if (!in)
    {
        throw std::runtime_error("'" + path + "': fewer values than the header declares");
    }
    if (in.peek() != std::ifstream::traits_type::eof())
    {
        throw std::runtime_error("'" + path + "': unexpected data after the last value");
    }
    return m;
}

inline void write_matrix(const std::string &path, const Matrix &m)
{
    if (m.data.size() != static_cast<size_t>(m.rows) * m.cols)
    {
        throw std::runtime_error("write_matrix: data size does not match rows * cols");
    }

    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        throw std::runtime_error("cannot create '" + path + "'");
    }
    out.write(kMatrixMagic, sizeof kMatrixMagic);
    out.write(reinterpret_cast<const char *>(&m.rows), sizeof m.rows);
    out.write(reinterpret_cast<const char *>(&m.cols), sizeof m.cols);
    out.write(reinterpret_cast<const char *>(m.data.data()),
              static_cast<std::streamsize>(m.data.size() * sizeof(float)));
    if (!out)
    {
        throw std::runtime_error("failed to write '" + path + "'");
    }
}