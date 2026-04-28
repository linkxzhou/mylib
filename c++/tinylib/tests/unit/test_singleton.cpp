// tests/unit/test_singleton.cpp
// Unit tests for q_singleton.h — Singleton pattern.
#include "doctest.h"
#include "tinylib_singleton.h"
#include <string>

using tinylib::Singleton;
using tinylib::CreateStatic;
using tinylib::CreateUsingNew;
using tinylib::DefaultLifetime;
using tinylib::PhoenixLifetime;
using tinylib::NoDestroyLifetime;

// Test class for singleton
class MySingleton : public Singleton<MySingleton, CreateStatic, DefaultLifetime> {
public:
  MySingleton() : value_(0) {}
  int value_;
};

TEST_CASE("Singleton: GetInstance returns same instance") {
  MySingleton* p1 = MySingleton::GetInstance();
  MySingleton* p2 = MySingleton::GetInstance();
  CHECK(p1 == p2);
}

TEST_CASE("Singleton: instance is usable") {
  MySingleton* p = MySingleton::GetInstance();
  p->value_ = 42;
  CHECK(MySingleton::GetInstance()->value_ == 42);
}

// Singleton using CreateUsingNew
class HeapSingleton : public Singleton<HeapSingleton, CreateUsingNew, DefaultLifetime> {
public:
  HeapSingleton() : data_("heap") {}
  std::string data_;
};

TEST_CASE("Singleton: CreateUsingNew creates on heap") {
  HeapSingleton* p = HeapSingleton::GetInstance();
  CHECK(p != nullptr);
  CHECK(p->data_ == "heap");
}

// Singleton with NoDestroyLifetime
class PersistentSingleton : public Singleton<PersistentSingleton, CreateStatic, NoDestroyLifetime> {
public:
  PersistentSingleton() : counter_(0) {}
  int counter_;
};

TEST_CASE("Singleton: NoDestroyLifetime — instance persists") {
  PersistentSingleton* p = PersistentSingleton::GetInstance();
  p->counter_ = 123;
  // Should still work after normal program flow (no atexit destruction)
  CHECK(PersistentSingleton::GetInstance()->counter_ == 123);
}

TEST_CASE("Q_Singleton alias compiles") {
  tinylib::Q_Singleton<MySingleton> *p = nullptr;
  (void)p;
}
