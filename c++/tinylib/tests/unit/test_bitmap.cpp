// tests/unit/test_bitmap.cpp
// Unit tests for q_bitmap.h — BitMap data structure.
#include "doctest.h"
#include "tinylib_bitmap.h"

using tinylib::BitMap;
using tinylib::BitMapException;

TEST_CASE("BitMap::SingleBitMap: basic set/get/clear") {
  // Allocate enough memory for 64 elements (single-bit)
  size_t mem_size = BitMap::SingleBitMap::CalcMemSize(64);
  std::vector<char> buffer(mem_size, 0);

  BitMap::SingleBitMap sbm;
  sbm.Create(buffer.data(), mem_size);

  // Initially all bits should be 0
  for (size_t i = 0; i < 64; i++) {
    CHECK(sbm.Get(i) == 0);
  }

  // Set bit 0
  sbm.Set(0);
  CHECK(sbm.Get(0) == 1);

  // Set bit 7
  sbm.Set(7);
  CHECK(sbm.Get(7) == 1);

  // Other bits still 0
  CHECK(sbm.Get(1) == 0);
  CHECK(sbm.Get(6) == 0);

  // Clear bit 0
  sbm.Clear(0);
  CHECK(sbm.Get(0) == 0);
  CHECK(sbm.Get(7) == 1);

  // ClearAll
  sbm.ClearAll();
  for (size_t i = 0; i < 64; i++) {
    CHECK(sbm.Get(i) == 0);
  }
}

TEST_CASE("BitMap::SingleBitMap: out-of-bounds Get returns -1") {
  size_t mem_size = BitMap::SingleBitMap::CalcMemSize(16);
  std::vector<char> buffer(mem_size, 0);

  BitMap::SingleBitMap sbm;
  sbm.Create(buffer.data(), mem_size);

  // Index beyond allocated memory should return -1
  int result = sbm.Get(9999);
  CHECK(result == -1);
}

TEST_CASE("BitMap::SingleBitMap: CalcMemSize returns reasonable size") {
  size_t mem_size = BitMap::SingleBitMap::CalcMemSize(100);
  CHECK(mem_size > 0);
  CHECK(mem_size >= sizeof(BitMap::SingleBitMap::BitMapHeader));
}

TEST_CASE("BitMap::SingleBitMap: Connect to existing data") {
  size_t mem_size = BitMap::SingleBitMap::CalcMemSize(64);
  std::vector<char> buffer(mem_size, 0);

  BitMap::SingleBitMap sbm;
  sbm.Create(buffer.data(), mem_size);
  sbm.Set(3);

  // Connect to same memory — should read same state
  BitMap::SingleBitMap sbm2;
  int ret = sbm2.Connect(buffer.data(), mem_size);
  CHECK(ret == 0);
  CHECK(sbm2.Get(3) == 1);
}

TEST_CASE("BitMap::SingleBitMap: Connect with wrong size fails") {
  size_t mem_size = BitMap::SingleBitMap::CalcMemSize(64);
  std::vector<char> buffer(mem_size, 0);

  BitMap::SingleBitMap sbm;
  sbm.Create(buffer.data(), mem_size);

  BitMap::SingleBitMap sbm2;
  int ret = sbm2.Connect(buffer.data(), mem_size + 1);
  CHECK(ret == -2);  // size mismatch
}

TEST_CASE("BitMap: multi-bit operations") {
  unsigned int bit_count = 2;
  size_t element_count = 64;
  size_t mem_size = BitMap::CalcMemSize(element_count, bit_count);
  std::vector<char> buffer(mem_size, 0);

  BitMap bm;
  bm.Create(buffer.data(), mem_size, bit_count);

  // Set bit 1 of element 0
  bm.Set(0, 1);
  CHECK(bm.Get(0, 1) == 1);
  // Bit 2 of element 0 should still be 0
  CHECK(bm.Get(0, 2) == 0);

  // Set bit 2 of element 0
  bm.Set(0, 2);
  CHECK(bm.Get(0, 2) == 1);

  // Clear bit 1 of element 0
  bm.Clear(0, 1);
  CHECK(bm.Get(0, 1) == 0);
  CHECK(bm.Get(0, 2) == 1);
}

TEST_CASE("BitMap: out-of-range bit throws") {
  unsigned int bit_count = 2;
  size_t element_count = 64;
  size_t mem_size = BitMap::CalcMemSize(element_count, bit_count);
  std::vector<char> buffer(mem_size, 0);

  BitMap bm;
  bm.Create(buffer.data(), mem_size, bit_count);

  // bit_num=3 exceeds bit_count=2
  CHECK_THROWS_AS(bm.Get(0, 3), BitMapException);
  CHECK_THROWS_AS(bm.Set(0, 3), BitMapException);
  CHECK_THROWS_AS(bm.Clear(0, 3), BitMapException);
}

TEST_CASE("BitMap: CalcMemSize with large but valid values") {
  // On 64-bit systems, size_t is 64-bit so this won't overflow
  // Just verify it returns a reasonable non-zero value
  size_t mem_size = BitMap::CalcMemSize(1000, 2);
  CHECK(mem_size > 0);
  CHECK(mem_size >= sizeof(BitMap::SingleBitMap::BitMapHeader));
}

TEST_CASE("BitMap: ClearAll specific bit layer") {
  unsigned int bit_count = 2;
  size_t element_count = 64;
  size_t mem_size = BitMap::CalcMemSize(element_count, bit_count);
  std::vector<char> buffer(mem_size, 0);

  BitMap bm;
  bm.Create(buffer.data(), mem_size, bit_count);

  // Set bits on both layers
  bm.Set(0, 1);
  bm.Set(0, 2);
  CHECK(bm.Get(0, 1) == 1);
  CHECK(bm.Get(0, 2) == 1);

  // ClearAll only layer 1 (bit_num=1)
  bm.ClearAll(1);
  CHECK(bm.Get(0, 1) == 0);
  CHECK(bm.Get(0, 2) == 1);

  // ClearAll all layers
  bm.ClearAll();
  CHECK(bm.Get(0, 1) == 0);
  CHECK(bm.Get(0, 2) == 0);
}

TEST_CASE("Q_Bitmap alias compiles") {
  tinylib::Q_Bitmap bm;
  // If this compiles, the alias is valid
  (void)bm;
}
