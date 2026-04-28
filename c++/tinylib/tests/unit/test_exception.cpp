// tests/unit/test_exception.cpp
// Unit tests for q_ex.h — Exception class hierarchy.
#include "doctest.h"
#include "tinylib_exception.h"

using tinylib::Exception;

TEST_CASE("Exception: what() returns the message") {
  Exception ex("hello world");
  CHECK(std::string(ex.what()) == "hello world");
}

TEST_CASE("Exception: empty message does not crash") {
  Exception ex("");
  CHECK(std::string(ex.what()) == "");
}

TEST_CASE("Exception: two-arg ctor includes errno message") {
  Exception ex("op failed", EINVAL);
  const std::string w = ex.what();
  // Message should contain our prefix
  CHECK(w.find("op failed") != std::string::npos);
}

TEST_CASE("Exception: copy constructor preserves what()") {
  Exception orig("copy me");
  Exception copy(orig);
  CHECK(std::string(copy.what()) == std::string(orig.what()));
}

TEST_CASE("Exception: catch by base std::exception works") {
  bool caught = false;
  try {
    throw Exception("thrown");
  } catch (const std::exception& e) {
    caught = true;
    CHECK(std::string(e.what()).find("thrown") != std::string::npos);
  }
  CHECK(caught);
}

TEST_CASE("Exception: derived class catchable as Exception") {
  struct MyEx : public Exception {
    explicit MyEx(const std::string& m) : Exception(m) {}
  };
  bool caught = false;
  try {
    throw MyEx("derived");
  } catch (const Exception& e) {
    caught = true;
    CHECK(std::string(e.what()).find("derived") != std::string::npos);
  }
  CHECK(caught);
}
