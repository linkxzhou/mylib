#ifndef TINYLIB_MEM_VECTOR_H
#define TINYLIB_MEM_VECTOR_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了基于共享内存的向量容器，用于跨进程数据共享。
// 支持在共享内存中存储固定大小的元素数组。
//
// 主要功能：
// 1. 基于共享内存的向量容器
// 2. 支持创建和连接共享内存
// 3. 支持随机访问（operator[]）
// 4. 支持迭代器遍历
// 5. 支持清空操作
// 6. 计算所需内存大小
//
// 使用注意事项：
// 1. 元素数量在创建时确定，不可动态增长
// 2. 需要通过CalcMemSize()计算所需内存大小
// 3. 创建和连接操作需要提供正确的内存地址
// 4. 元素类型必须支持拷贝构造
// 5. 跨进程使用时需要确保元素类型一致
// 6. 不支持动态内存分配，所有数据在共享内存中
// 7. 多进程访问时需要外部同步机制

#include "tinylib_exception.h"
#include <cassert>
#include <cstring>
#include <iterator>
#include <sstream>
#include <string>

namespace tinylib {

struct MemVectorException : public Exception {
  explicit MemVectorException(const std::string& message) : Exception(message) {}
  MemVectorException(const std::string& message, int err)
      : Exception(message, err) {}
  ~MemVectorException() noexcept {}
};

template <typename T>
class MemVector {
public:
  MemVector() : header_(nullptr), data_(nullptr) {}

  MemVector(const MemVector<T>& other)
      : header_(other.header_), data_(other.data_) {}

  bool operator==(const MemVector<T>& other) const {
    return header_ == other.header_ && data_ == other.data_;
  }

  bool operator!=(const MemVector<T>& other) const {
    return header_ != other.header_ || data_ != other.data_;
  }

  static size_t CalcMemSize(size_t count) {
    return sizeof(T) * count + sizeof(MemVectorHeader);
  }

  void Create(void* addr, size_t size);

  void Connect(void* addr) {
    Init(addr);
    assert(header_->block_size == sizeof(T));
  }

  size_t size() const { return header_->block_count; }

  size_t GetMemSize() const { return header_->mem_size; }

  void Clear();

  std::string Desc() const;

  class MemVectorIterator
      : public std::iterator<std::random_access_iterator_tag, T> {
  public:
    MemVectorIterator(MemVector* mem_vector, size_t index)
        : mem_vector_(mem_vector), index_(index) {}

    MemVectorIterator& operator++() {
      ++index_;
      return *this;
    }

    MemVectorIterator operator++(int) {
      MemVectorIterator tmp = *this;
      ++index_;
      return tmp;
    }

    bool operator==(const MemVectorIterator& other) const {
      return index_ == other.index_ && mem_vector_ == other.mem_vector_;
    }

    bool operator!=(const MemVectorIterator& other) const {
      return index_ != other.index_ || mem_vector_ != other.mem_vector_;
    }

    T& operator*() const { return (*mem_vector_)[index_]; }

    T* operator->() const { return &(*mem_vector_)[index_]; }

  private:
    MemVector* mem_vector_;
    size_t index_;
  };

  using iterator = MemVectorIterator;

  MemVectorIterator begin() { return MemVectorIterator(this, 0); }

  MemVectorIterator end() { return MemVectorIterator(this, header_->block_count); }

  T& operator[](size_t index) {
    if (index >= header_->block_count) {
      std::ostringstream oss;
      oss << "[MemVector::operator[]] index beyond : index = " << index
          << " >= " << header_->block_count;
      throw MemVectorException(oss.str());
    }

    return *reinterpret_cast<T*>(
        reinterpret_cast<char*>(data_) + index * header_->block_size);
  }

  void* GetAddr() { return header_; }

  struct MemVectorHeader {
    size_t mem_size;
    size_t block_count;
    size_t block_size;
  } __attribute__((packed));

private:
  void Init(void* addr) {
    header_ = static_cast<MemVectorHeader*>(addr);
    data_ = reinterpret_cast<char*>(header_) + sizeof(MemVectorHeader);
  }

  MemVectorHeader* header_;
  void* data_;
};

template <typename T>
void MemVector<T>::Create(void* addr, size_t size) {
  size_t block_size = sizeof(T);

  if (size <= sizeof(MemVectorHeader) ||
      ((size - sizeof(MemVectorHeader)) / block_size == 0)) {
    throw MemVectorException("[MemVector::Create] memory size not enough.");
  }

  Init(addr);

  std::memset(addr, 0x00, size);

  header_->mem_size = size;
  header_->block_count = (size - sizeof(MemVectorHeader)) / block_size;
  header_->block_size = block_size;
}

template <typename T>
void MemVector<T>::Clear() {
  assert(header_);
  std::memset(data_, 0x00, header_->block_size * header_->block_count);
}

template <typename T>
std::string MemVector<T>::Desc() const {
  std::ostringstream oss;
  oss << "[MemVector] [mem_size=" << header_->mem_size << "] "
      << "[block_count=" << header_->block_count << "] "
      << "[block_size=" << header_->block_size << "]\n";
  oss << "[~MemVector]";
  return oss.str();
}

template <typename T>
using Q_MemVector = MemVector<T>;

} // namespace tinylib

#endif // TINYLIB_MEM_VECTOR_H
