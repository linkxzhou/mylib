// tests/unit/test_functor.cpp
// Unit tests for tc_functor.h — Generic functor and functor wrapper.
#include "doctest.h"
#include "tinylib_functor.h"

#include <string>

// ---------------------------------------------------------------------------
// Functor with free function
// ---------------------------------------------------------------------------

static int testFreeFunc(const std::string& s, int i) {
  return static_cast<int>(s.size()) + i;
}

TEST_CASE("Functor: bind free function") {
  using namespace tinylib;
  Functor<int, TL::TLMaker<const std::string&, int>::Result> cmd(testFreeFunc);
  std::string s("hello");
  int result = cmd(s, 10);
  CHECK(result == 5 + 10);  // "hello".size() = 5, + 10 = 15
}

// ---------------------------------------------------------------------------
// Functor with function object
// ---------------------------------------------------------------------------

struct TestFunctorObj {
  int operator()(const std::string& s, int i) {
    return static_cast<int>(s.size()) * i;
  }
};

TEST_CASE("Functor: bind function object") {
  using namespace tinylib;
  TestFunctorObj obj;
  Functor<int, TL::TLMaker<const std::string&, int>::Result> cmd(obj);
  std::string s("hi");
  int result = cmd(s, 3);
  CHECK(result == 2 * 3);  // "hi".size() = 2, * 3 = 6
}

// ---------------------------------------------------------------------------
// FunctorWrapper (binds arguments via Functor)
// ---------------------------------------------------------------------------

TEST_CASE("FunctorWrapper: pre-bind arguments via Functor") {
  using namespace tinylib;
  Functor<int, TL::TLMaker<const std::string&, int>::Result> cmd(testFreeFunc);
  std::string s("world");
  FunctorWrapper<Functor<int, TL::TLMaker<const std::string&, int>::Result>>
    fwrapper(cmd, s, 5);
  fwrapper();  // calls testFreeFunc("world", 5)
}

// ---------------------------------------------------------------------------
// Functor with void return type
// ---------------------------------------------------------------------------

static void voidFreeFunc(const std::string& s, int i) {
  (void)s;
  (void)i;
}

TEST_CASE("Functor: void return type") {
  using namespace tinylib;
  Functor<void, TL::TLMaker<const std::string&, int>::Result> cmd(voidFreeFunc);
  std::string s("test");
  cmd(s, 42);  // Should not crash
}

// ---------------------------------------------------------------------------
// Functor with no arguments
// ---------------------------------------------------------------------------

static int noArgFunc() { return 42; }

TEST_CASE("Functor: bind function with no arguments") {
  using namespace tinylib;
  Functor<int, TL::EmptyType> cmd(noArgFunc);
  int result = cmd();
  CHECK(result == 42);
}

// ---------------------------------------------------------------------------
// Functor copy
// ---------------------------------------------------------------------------

TEST_CASE("Functor: copy constructor") {
  using namespace tinylib;
  Functor<int, TL::TLMaker<const std::string&, int>::Result> cmd1(testFreeFunc);
  Functor<int, TL::TLMaker<const std::string&, int>::Result> cmd2(cmd1);
  std::string s("test");
  int result = cmd2(s, 5);
  CHECK(result == 4 + 5);  // "test".size() = 4, + 5 = 9
}

// ---------------------------------------------------------------------------
// Functor assignment
// ---------------------------------------------------------------------------

TEST_CASE("Functor: assignment operator") {
  using namespace tinylib;
  Functor<int, TL::TLMaker<const std::string&, int>::Result> cmd1(testFreeFunc);
  Functor<int, TL::TLMaker<const std::string&, int>::Result> cmd2(testFreeFunc);
  cmd2 = cmd1;
  std::string s("ab");
  int result = cmd2(s, 3);
  CHECK(result == 2 + 3);  // "ab".size() = 2, + 3 = 5
}

// ---------------------------------------------------------------------------
// FunctorWrapperInterface
// ---------------------------------------------------------------------------

TEST_CASE("FunctorWrapperInterface: abstract interface exists") {
  tinylib::FunctorWrapperInterface* p = nullptr;
  (void)p;
}
