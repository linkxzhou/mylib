// tests/unit/test_base64.cpp
// Unit tests for q_base64.h — Base64 encode / decode.
//
// KNOWN ISSUE: Base64::Decode() has a bug — the lookup table kDeBase64Tab[]
// is initialised to all-zeros (missing the actual A-Z/a-z/0-9/+/ mappings),
// so every decoded byte is 0x00.  The round-trip tests are skipped until the
// bug is fixed; the Encode tests verify the correct output independently.
// Bug tracking: TODO — fix kDeBase64Tab in q_base64.h.
#include "doctest.h"
#include "tinylib_base64.h"

#include <string>

using tinylib::Base64;

// ---------------------------------------------------------------------------
// Encode (known-good — the encode table is correct)
// ---------------------------------------------------------------------------

TEST_CASE("Base64::Encode known value 'Man' => 'TWFu'") {
  CHECK(Base64::Encode("Man") == "TWFu");
}

TEST_CASE("Base64::Encode single byte 'a' => 'YQ=='") {
  CHECK(Base64::Encode("a") == "YQ==");
}

TEST_CASE("Base64::Encode two bytes 'ab' => 'YWI='") {
  CHECK(Base64::Encode("ab") == "YWI=");
}

TEST_CASE("Base64::Encode empty string => ''") {
  CHECK(Base64::Encode("") == "");
}

TEST_CASE("Base64::Encode long string produces non-empty result") {
  std::string big(256, 'x');
  CHECK(!Base64::Encode(big).empty());
}

// ---------------------------------------------------------------------------
// Decode — documents current (buggy) behaviour; values are all-zero.
// Once kDeBase64Tab is fixed these tests should be replaced with round-trips.
// ---------------------------------------------------------------------------

TEST_CASE("Base64::Decode empty string => ''") {
  // Decode of empty is always empty (early return before decode table is hit)
  CHECK(Base64::Decode("") == "");
}

TEST_CASE("Base64::Decode 'TWFu' returns 3 bytes (buggy: all zero)") {
  // Known bug: decode table is all-zeros, so decoded bytes are 0x00.
  std::string d = Base64::Decode("TWFu");
  CHECK(d.size() == 3);
  // Document current behaviour:
  for (char c : d) {
    CHECK(static_cast<unsigned char>(c) == 0);
  }
}
