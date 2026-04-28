#ifndef TINYLIB_BITMAP_H
#define TINYLIB_BITMAP_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了位图（BitMap）数据结构，用于高效地存储和操作大量的布尔值。
// 支持单位和多位位图，可以持久化到文件。
//
// 主要功能：
// 1. 位的设置、清除和查询操作
// 2. 支持多位位图（每个元素多个位）
// 3. 内存映射支持，可以创建或连接已有内存
// 4. 持久化功能，可以保存到文件或从文件加载
// 5. 版本检查，确保数据兼容性
//
// 使用注意事项：
// 1. 位索引从0开始，位编号从1开始
// 2. 内存大小需要通过CalcMemSize()计算
// 3. 创建和连接操作需要提供正确的内存大小
// 4. 文件操作失败返回负数错误码
// 5. 多位位图的内存大小必须是位数的整数倍
// 6. 使用宏定义进行位操作，性能高效
// 7. 支持版本检查，防止数据格式不匹配

#include "tinylib_exception.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace tinylib {

struct BitMapException : public Exception {
  explicit BitMapException(const std::string& message) : Exception(message) {}
  ~BitMapException() noexcept {}
};

class BitMap {
public:
  class SingleBitMap {
  public:
    static constexpr int kMagicBits[8] = {0x80, 0x40, 0x20, 0x10,
                                          0x08, 0x04, 0x02, 0x01};

#define SET_BIT(n, m) ((n) | kMagicBits[m])
#define CLEAR_BIT(n, m) ((n) & (~kMagicBits[m]))
#define GET_BIT(n, m) ((n) & kMagicBits[m])

    static constexpr int kBitmapVersion = 1;

    static size_t CalcMemSize(size_t element_count) {
      assert(element_count > 0);

      element_count--;
      size_t mem_size = element_count / 8 + 1;
      mem_size += sizeof(BitMapHeader);
      return mem_size;
    }

    void Create(void* addr, size_t size) {
      std::memset(addr, 0, size);

      header_ = static_cast<BitMapHeader*>(addr);
      header_->version = kBitmapVersion;
      header_->mem_size = size;

      data_ = reinterpret_cast<unsigned char*>(addr) + sizeof(BitMapHeader);
    }

    int Connect(void* addr, size_t size) {
      header_ = static_cast<BitMapHeader*>(addr);
      if (header_->version != kBitmapVersion) {
        return -1;
      }
      if (size != header_->mem_size) {
        return -2;
      }

      data_ = reinterpret_cast<unsigned char*>(addr) + sizeof(BitMapHeader);
      return 0;
    }

    int Get(size_t index) {
      if (index / 8 >= (header_->mem_size - sizeof(BitMapHeader))) {
        return -1;
      }
      unsigned char* p = data_ + index / 8;
      return GET_BIT(*p, index % 8) > 0 ? 1 : 0;
    }

    int Set(size_t index) {
      if (index / 8 >= (header_->mem_size - sizeof(BitMapHeader))) {
        return -1;
      }

      unsigned char* p = data_ + index / 8;
      *p = SET_BIT(*p, index % 8);
      return static_cast<int>(*p) > 0 ? 1 : 0;
    }

    int Clear(size_t index) {
      if (index / 8 >= (header_->mem_size - sizeof(BitMapHeader))) {
        return -1;
      }

      unsigned char* p = data_ + index / 8;
      *p = CLEAR_BIT(*p, index % 8);
      return static_cast<int>(*p) > 0 ? 1 : 0;
    }

    int ClearAll() {
      std::memset(data_, 0, header_->mem_size - sizeof(BitMapHeader));
      return 0;
    }

    int DumpToFile(const std::string& file_path) {
      FILE* fp = std::fopen(file_path.c_str(), "wb");
      if (fp == nullptr) {
        return -1;
      }

      size_t ret = std::fwrite(header_, 1, header_->mem_size, fp);
      std::fclose(fp);

      if (ret == header_->mem_size) {
        return 0;
      }
      return -1;
    }

    int LoadFromFile(const std::string& file_path) {
      FILE* fp = std::fopen(file_path.c_str(), "rb");
      if (fp == nullptr) {
        return -1;
      }

      std::fseek(fp, 0L, SEEK_END);
      size_t file_size = std::ftell(fp);
      if (file_size != header_->mem_size) {
        std::fclose(fp);
        return -2;
      }

      std::fseek(fp, 0L, SEEK_SET);

      const size_t kBufferSize = 1024 * 1024 * 10;
      size_t total_read = 0;
      char* buffer = new char[kBufferSize];

      while (true) {
        int ret = std::fread(buffer, 1, kBufferSize, fp);
        if (ret == 0) {
          break;
        }

        if (total_read == 0) {
          BitMapHeader* tmp = reinterpret_cast<BitMapHeader*>(buffer);
          if (tmp->version != SingleBitMap::kBitmapVersion) {
            std::fclose(fp);
            delete[] buffer;
            return -3;
          }
          if (tmp->mem_size != header_->mem_size) {
            std::fclose(fp);
            delete[] buffer;
            return -2;
          }
        }

        std::memcpy(reinterpret_cast<char*>(header_) + total_read, buffer, ret);
        total_read += ret;
      }

      std::fclose(fp);
      delete[] buffer;

      if (total_read != header_->mem_size) {
        return -2;
      }
      return 0;
    }

    struct BitMapHeader {
      char version;
      size_t mem_size;
    } __attribute__((packed));

    BitMapHeader* GetAddr() const { return header_; }

    size_t GetMemSize() const { return header_->mem_size; }

  private:
    BitMapHeader* header_;
    unsigned char* data_;
  };

  static size_t CalcMemSize(size_t element_count, unsigned int bit_count = 1) {
    size_t n = SingleBitMap::CalcMemSize(element_count);
    if (n * bit_count < n) {
      throw BitMapException("[BitMap::CalcMemSize] memory overflow error");
    }
    return n * bit_count;
  }

  void Create(void* addr, size_t size, unsigned int bit_count = 1) {
    assert(bit_count != 0);
    assert(size % bit_count == 0);

    SingleBitMap bitmap;
    size_t n = size / bit_count;
    for (unsigned int i = 0; i < bit_count; i++) {
      bitmap.Create(reinterpret_cast<char*>(addr) + i * n, n);
      bitmaps_.push_back(bitmap);
    }
  }

  int Connect(void* addr, size_t size, unsigned int bit_count = 1) {
    assert(bit_count != 0);
    assert(size % bit_count == 0);

    SingleBitMap bitmap;
    size_t n = size / bit_count;
    for (unsigned int i = 0; i < bit_count; i++) {
      int ret = bitmap.Connect(reinterpret_cast<char*>(addr) + i * n, n);
      if (ret != 0) {
        return ret;
      }
      bitmaps_.push_back(bitmap);
    }

    return 0;
  }

  int Get(size_t index, unsigned int bit_num = 1) {
    assert(bit_num != 0);

    if (bit_num > bitmaps_.size()) {
      throw BitMapException("[BitMap::Get] bit beyond range");
    }

    return bitmaps_[bit_num - 1].Get(index);
  }

  int Set(size_t index, unsigned int bit_num = 1) {
    assert(bit_num != 0);

    if (bit_num > bitmaps_.size()) {
      throw BitMapException("[BitMap::Set] bit beyond range");
    }

    return bitmaps_[bit_num - 1].Set(index);
  }

  int Clear(size_t index, unsigned int bit_num = 1) {
    assert(bit_num != 0);

    if (bit_num > bitmaps_.size()) {
      throw BitMapException("[BitMap::Clear] bit beyond range");
    }

    return bitmaps_[bit_num - 1].Clear(index);
  }

  int ClearAll(unsigned int bit_num = static_cast<unsigned int>(-1)) {
    assert(bit_num != 0);

    if (bit_num != static_cast<unsigned int>(-1) && bit_num > bitmaps_.size()) {
      throw BitMapException("[BitMap::ClearAll] bit beyond range");
    }

    for (size_t i = 0; i < bitmaps_.size(); i++) {
      if (bit_num == static_cast<unsigned int>(-1) || bit_num == i + 1) {
        bitmaps_[i].ClearAll();
      }
    }

    return 0;
  }

  int DumpToFile(const std::string& file_path) {
    FILE* fp = std::fopen(file_path.c_str(), "wb");
    if (fp == nullptr) {
      return -1;
    }

    for (size_t i = 0; i < bitmaps_.size(); i++) {
      size_t ret = std::fwrite(bitmaps_[i].GetAddr(), 1, bitmaps_[i].GetMemSize(), fp);
      if (ret != bitmaps_[i].GetMemSize()) {
        std::fclose(fp);
        return -1;
      }
    }
    std::fclose(fp);
    return 0;
  }

  int LoadFromFile(const std::string& file_path) {
    FILE* fp = std::fopen(file_path.c_str(), "rb");
    if (fp == nullptr) {
      return -1;
    }

    size_t total_size = 0;
    for (size_t i = 0; i < bitmaps_.size(); i++) {
      total_size += bitmaps_[i].GetMemSize();
    }

    std::fseek(fp, 0L, SEEK_END);
    size_t file_size = std::ftell(fp);
    if (file_size != total_size) {
      std::fclose(fp);
      return -2;
    }

    std::fseek(fp, 0L, SEEK_SET);

    const size_t kBufferSize = 1024 * 1024 * 10;
    size_t total_read = 0;
    char* buffer = new char[kBufferSize];

    while (true) {
      int ret = std::fread(buffer, 1, kBufferSize, fp);
      if (ret == 0) {
        break;
      }

      if (total_read == 0) {
        SingleBitMap::BitMapHeader* tmp =
            reinterpret_cast<SingleBitMap::BitMapHeader*>(buffer);
        if (tmp->version != SingleBitMap::kBitmapVersion) {
          std::fclose(fp);
          delete[] buffer;
          return -3;
        }
        if (tmp->mem_size != bitmaps_[0].GetMemSize()) {
          std::fclose(fp);
          delete[] buffer;
          return -2;
        }
      }

      std::memcpy(reinterpret_cast<char*>(bitmaps_[0].GetAddr()) + total_read,
                  buffer, ret);
      total_read += ret;
    }

    std::fclose(fp);
    delete[] buffer;

    if (total_read != total_size) {
      return -2;
    }
    return 0;
  }

private:
  std::vector<SingleBitMap> bitmaps_;
};

using Q_Bitmap = BitMap;

} // namespace tinylib

#endif // TINYLIB_BITMAP_H
