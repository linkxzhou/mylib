// tests/unit/test_pack.cpp
// Unit tests for q_pack.h — PackIn / PackOut serialization.
#include "doctest.h"
#include "tinylib_pack.h"

using tinylib::PackIn;
using tinylib::PackOut;
using tinylib::PackException;

TEST_CASE("PackIn/PackOut: round-trip single string") {
  PackIn pi;
  pi << std::string("hello");
  const std::string& buf = pi.topacket();
  REQUIRE(buf.size() > 0);

  PackOut po(buf.c_str(), buf.size());
  std::string out;
  po >> out;
  CHECK(out == "hello");
}

TEST_CASE("PackIn/PackOut: round-trip multiple strings") {
  PackIn pi;
  pi << std::string("key") << std::string("value") << std::string("extra");
  const std::string& buf = pi.topacket();

  PackOut po(buf.c_str(), buf.size());
  std::string k, v, e;
  po >> k >> v >> e;
  CHECK(k == "key");
  CHECK(v == "value");
  CHECK(e == "extra");
}

TEST_CASE("PackIn/PackOut: empty string") {
  PackIn pi;
  pi << std::string("");
  const std::string& buf = pi.topacket();

  PackOut po(buf.c_str(), buf.size());
  std::string out;
  po >> out;
  CHECK(out == "");
}

TEST_CASE("PackIn/PackOut: binary data with null bytes") {
  std::string binary_data("a\0b\0c", 5);
  PackIn pi;
  pi << binary_data;
  const std::string& buf = pi.topacket();

  PackOut po(buf.c_str(), buf.size());
  std::string out;
  po >> out;
  CHECK(out == binary_data);
}

TEST_CASE("PackOut: throws on buffer underrun (corrupted length)") {
  // 4 bytes but wrong length field
  uint32_t bad_len = htonl(1000);  // claims 1000 bytes but buffer is tiny
  std::string buf(reinterpret_cast<const char*>(&bad_len), sizeof(bad_len));

  PackOut po(buf.c_str(), buf.size());
  std::string out;
  CHECK_THROWS_AS(po >> out, PackException);
}

TEST_CASE("PackOut: throws when reading past end") {
  PackIn pi;
  pi << std::string("data");
  const std::string& buf = pi.topacket();

  PackOut po(buf.c_str(), buf.size());
  std::string first, second;
  po >> first;
  CHECK(first == "data");
  // Second read should fail — no more data
  CHECK_THROWS_AS(po >> second, PackException);
}

TEST_CASE("PackIn: clear() resets the buffer") {
  PackIn pi;
  pi << std::string("before");
  CHECK(pi.length() > 0);
  pi.clear();
  CHECK(pi.length() == 0);
  // After clear, buffer is empty
  pi << std::string("after");
  PackOut po(pi.topacket().c_str(), pi.topacket().size());
  std::string out;
  po >> out;
  CHECK(out == "after");
}

TEST_CASE("PackIn/PackOut: large string") {
  std::string large(10000, 'X');
  PackIn pi;
  pi << large;
  const std::string& buf = pi.topacket();

  PackOut po(buf.c_str(), buf.size());
  std::string out;
  po >> out;
  CHECK(out == large);
}
