// tests/unit/test_md5.cpp
// Unit tests for tc_md5.h — Md5 hash utility.
#include "doctest.h"
#include "tinylib_md5.h"

#include <string>

using tinylib::Md5;

TEST_CASE("Md5::Md5Str returns 32-char hex string") {
  std::string h = Md5::Md5Str("hello");
  CHECK(h.size() == 32);
  // Verify it's all hex digits
  for (char c : h) {
    CHECK(((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')));
  }
}

TEST_CASE("Md5::Md5Str known value for empty string") {
  // MD5("") = d41d8cd98f00b204e9800998ecf8427e
  CHECK(Md5::Md5Str("") == "d41d8cd98f00b204e9800998ecf8427e");
}

TEST_CASE("Md5::Md5Str known value for 'abc'") {
  // MD5("abc") = 900150983cd24fb0d6963f7d28e17f72
  CHECK(Md5::Md5Str("abc") == "900150983cd24fb0d6963f7d28e17f72");
}

TEST_CASE("Md5::Md5Str is deterministic") {
  CHECK(Md5::Md5Str("tinylib") == Md5::Md5Str("tinylib"));
}

TEST_CASE("Md5::Md5Bin returns 16-byte binary") {
  std::string b = Md5::Md5Bin("hello");
  CHECK(b.size() == 16);
}

TEST_CASE("Md5::Md5Str and Md5Bin are consistent") {
  // Hex-encode Md5Bin and compare with Md5Str
  std::string bin = Md5::Md5Bin("test");
  std::string str = Md5::Md5Str("test");
  REQUIRE(bin.size() == 16);
  REQUIRE(str.size() == 32);
  static const char kHex[] = "0123456789abcdef";
  std::string hex;
  hex.reserve(32);
  for (unsigned char c : bin) {
    hex += kHex[(c >> 4) & 0xf];
    hex += kHex[c & 0xf];
  }
  CHECK(hex == str);
}
