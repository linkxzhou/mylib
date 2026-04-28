// tests/unit/test_autoptr.cpp
// Unit tests for q_autoptr.h — HandleBase / AutoPtr.
#include "doctest.h"
#include "tinylib_autoptr.h"

using tinylib::AutoPtr;
using tinylib::HandleBase;

// A minimal concrete HandleBase subclass that records destruction.
struct Obj : public HandleBase {
  explicit Obj(bool* destroyed) : destroyed_(destroyed) {}
  ~Obj() override { *destroyed_ = true; }
  bool* destroyed_;
};

TEST_CASE("AutoPtr: single owner, ref count is 1") {
  bool destroyed = false;
  {
    AutoPtr<Obj> p(new Obj(&destroyed));
    CHECK(p->GetRef() == 1);
  }
  CHECK(destroyed);  // object deleted when ptr goes out of scope
}

TEST_CASE("AutoPtr: copy increases ref count to 2") {
  bool destroyed = false;
  AutoPtr<Obj> p1(new Obj(&destroyed));
  {
    AutoPtr<Obj> p2(p1);
    CHECK(p1->GetRef() == 2);
    CHECK(!destroyed);
  }
  CHECK(p1->GetRef() == 1);
  CHECK(!destroyed);
}

TEST_CASE("AutoPtr: last copy released, object is destroyed") {
  bool destroyed = false;
  {
    AutoPtr<Obj> p1(new Obj(&destroyed));
    AutoPtr<Obj> p2(p1);
    CHECK(!destroyed);
  }
  CHECK(destroyed);
}

TEST_CASE("AutoPtr: assignment operator") {
  bool d1 = false, d2 = false;
  AutoPtr<Obj> p1(new Obj(&d1));
  AutoPtr<Obj> p2(new Obj(&d2));
  p2 = p1;          // p2 releases old obj (d2 freed), now shares p1's obj
  CHECK(d2);        // old object behind p2 was released
  CHECK(p1->GetRef() == 2);
  CHECK(!d1);
}

TEST_CASE("AutoPtr: null default construction") {
  AutoPtr<Obj> p;
  CHECK(!p);
  CHECK(p.Get() == nullptr);
}

TEST_CASE("AutoPtr: bool operator") {
  bool d = false;
  AutoPtr<Obj> p(new Obj(&d));
  CHECK(p);
}
