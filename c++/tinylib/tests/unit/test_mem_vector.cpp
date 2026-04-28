// tests/unit/test_mem_vector.cpp
// Unit tests for q_mem_vector.h — MemVector (shared-memory vector).
#include "doctest.h"
#include "tinylib_mem_vector.h"

using tinylib::MemVector;

TEST_CASE("MemVector: CalcMemSize returns reasonable size") {
  size_t mem_size = MemVector<int>::CalcMemSize(100);
  CHECK(mem_size > 0);
  CHECK(mem_size >= sizeof(MemVector<int>::MemVectorHeader));
  CHECK(mem_size >= 100 * sizeof(int));
}

TEST_CASE("MemVector: Create and size") {
  size_t count = 10;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);
  CHECK(mv.size() == count);
}

TEST_CASE("MemVector: operator[] read/write") {
  size_t count = 5;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);

  // Write values
  for (size_t i = 0; i < count; i++) {
    mv[i] = static_cast<int>(i * 10);
  }

  // Read values back
  for (size_t i = 0; i < count; i++) {
    CHECK(mv[i] == static_cast<int>(i * 10));
  }
}

TEST_CASE("MemVector: operator[] out of bounds throws") {
  size_t count = 5;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);

  CHECK_THROWS_AS(mv[count], tinylib::MemVectorException);
}

TEST_CASE("MemVector: Clear zeros all data") {
  size_t count = 3;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);

  mv[0] = 11;
  mv[1] = 22;
  mv[2] = 33;

  mv.Clear();

  CHECK(mv[0] == 0);
  CHECK(mv[1] == 0);
  CHECK(mv[2] == 0);
}

TEST_CASE("MemVector: iterator traversal") {
  size_t count = 4;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);

  for (size_t i = 0; i < count; i++) {
    mv[i] = static_cast<int>(i + 1);
  }

  int sum = 0;
  for (auto it = mv.begin(); it != mv.end(); ++it) {
    sum += *it;
  }
  CHECK(sum == 1 + 2 + 3 + 4);
}

TEST_CASE("MemVector: Connect validates block_size") {
  size_t count = 5;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);

  // Connect should verify block_size == sizeof(int)
  MemVector<int> mv2;
  mv2.Connect(buffer.data());
  CHECK(mv2.size() == count);
}

TEST_CASE("MemVector: Desc returns non-empty string") {
  size_t count = 3;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);
  std::string desc = mv.Desc();
  CHECK(desc.empty() == false);
}

TEST_CASE("MemVector: GetMemSize returns correct value") {
  size_t count = 7;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);
  CHECK(mv.GetMemSize() == mem_size);
}

TEST_CASE("MemVector: GetAddr returns non-null") {
  size_t count = 3;
  size_t mem_size = MemVector<int>::CalcMemSize(count);
  std::vector<char> buffer(mem_size, 0);

  MemVector<int> mv;
  mv.Create(buffer.data(), mem_size);
  CHECK(mv.GetAddr() != nullptr);
}

TEST_CASE("MemVector: Create with insufficient memory throws") {
  std::vector<char> tiny_buffer(10, 0);  // Way too small
  MemVector<int> mv;
  CHECK_THROWS_AS(mv.Create(tiny_buffer.data(), 10), tinylib::MemVectorException);
}

TEST_CASE("Q_MemVector alias compiles") {
  tinylib::Q_MemVector<int> mv;
  (void)mv;
}
