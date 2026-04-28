// tests/unit/test_hash_fun.cpp
// Unit tests for q_hash_fun.h — MagicStringHash / Hash functors.
#include "doctest.h"
#include "tinylib_hash_fun.h"

#include <string>
#include <unordered_set>

using tinylib::MagicStringHash;

TEST_CASE("MagicStringHash: deterministic — same string gives same hash") {
  MagicStringHash h;
  CHECK(h("hello") == h("hello"));
  CHECK(h("")       == h(""));
  CHECK(h("abc123") == h("abc123"));
}

TEST_CASE("MagicStringHash: different strings typically give different hash") {
  MagicStringHash h;
  CHECK(h("abc") != h("xyz"));
  CHECK(h("a")   != h("b"));
}

TEST_CASE("MagicStringHash: empty string does not crash") {
  MagicStringHash h;
  size_t val = h("");
  (void)val;  // just verify it runs
}

TEST_CASE("MagicStringHash: long string (100KB) does not crash") {
  MagicStringHash h;
  std::string big(100 * 1024, 'x');
  size_t val = h(big);
  (void)val;
}

TEST_CASE("MagicStringHash usable as unordered_map / unordered_set key") {
  std::unordered_set<std::string, MagicStringHash> s;
  s.insert("foo");
  s.insert("bar");
  CHECK(s.count("foo") == 1);
  CHECK(s.count("baz") == 0);
}
