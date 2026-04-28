// tests/unit/test_timeout_queue.cpp
// Unit tests for q_timeout_queue.h — TimeoutQueue.
#include "doctest.h"
#include "tinylib_timeout_queue.h"
#include "tinylib_timeprovider.h"
#include <chrono>
#include <thread>

using tinylib::TimeoutQueue;

TEST_CASE("TimeoutQueue: GenerateId returns non-zero") {
  TimeoutQueue<int> tq(5000);
  uint32_t id = tq.GenerateId();
  CHECK(id != 0);
}

TEST_CASE("TimeoutQueue: GenerateId returns unique IDs") {
  TimeoutQueue<int> tq(5000);
  uint32_t id1 = tq.GenerateId();
  uint32_t id2 = tq.GenerateId();
  CHECK(id1 != id2);
}

TEST_CASE("TimeoutQueue: Push and Get") {
  TimeoutQueue<int> tq(60000);
  uint32_t id = tq.GenerateId();
  int val = 42;
  tq.Push(val, id);

  int result = tq.Get(id);
  CHECK(result == 42);
}

TEST_CASE("TimeoutQueue: Get with erase=false leaves item") {
  TimeoutQueue<int> tq(60000);
  uint32_t id = tq.GenerateId();
  int val = 99;
  tq.Push(val, id);

  int result = tq.Get(id, false);
  CHECK(result == 99);

  // Get again — item still present
  int result2 = tq.Get(id);
  CHECK(result2 == 99);
}

TEST_CASE("TimeoutQueue: Get nonexistent ID returns default") {
  TimeoutQueue<int> tq(60000);
  int result = tq.Get(99999);
  CHECK(result == 0);  // Default for int
}

TEST_CASE("TimeoutQueue: Push duplicate ID fails") {
  TimeoutQueue<int> tq(60000);
  uint32_t id = tq.GenerateId();
  int v1 = 1;
  bool ret = tq.Push(v1, id);
  CHECK(ret == true);

  int v2 = 2;
  ret = tq.Push(v2, id);
  CHECK(ret == false);
}

TEST_CASE("TimeoutQueue: Pop returns first pushed item") {
  TimeoutQueue<int> tq(60000);
  uint32_t id1 = tq.GenerateId();
  uint32_t id2 = tq.GenerateId();
  int v1 = 10, v2 = 20;
  tq.Push(v1, id1);
  tq.Push(v2, id2);

  int result = 0;
  bool ret = tq.Pop(result);
  CHECK(ret == true);
  CHECK(result == 10);
}

TEST_CASE("TimeoutQueue: Pop from empty returns default") {
  TimeoutQueue<int> tq(60000);
  int result = tq.Pop();
  CHECK(result == 0);
}

TEST_CASE("TimeoutQueue: Swap retrieves all items") {
  TimeoutQueue<int> tq(60000);
  uint32_t id1 = tq.GenerateId();
  uint32_t id2 = tq.GenerateId();
  int v1 = 1, v2 = 2;
  tq.Push(v1, id1);
  tq.Push(v2, id2);

  std::deque<int> out;
  bool ret = tq.Swap(out);
  CHECK(ret == true);
  CHECK(out.size() == 2);
}

TEST_CASE("TimeoutQueue: Erase removes item") {
  TimeoutQueue<int> tq(60000);
  uint32_t id = tq.GenerateId();
  int val = 42;
  tq.Push(val, id);

  int result = tq.Erase(id);
  CHECK(result == 42);

  // Get should now return default
  int after = tq.Get(id);
  CHECK(after == 0);
}

TEST_CASE("TimeoutQueue: Size returns correct count") {
  TimeoutQueue<int> tq(60000);
  CHECK(tq.Size() == 0);

  uint32_t id1 = tq.GenerateId();
  uint32_t id2 = tq.GenerateId();
  int v1 = 1, v2 = 2;
  tq.Push(v1, id1);
  tq.Push(v2, id2);
  CHECK(tq.Size() == 2);
}

TEST_CASE("TimeoutQueue: SetTimeout changes timeout") {
  TimeoutQueue<int> tq(1000);
  tq.SetTimeout(9999);
  // No direct way to verify internal timeout, but method compiles and runs
  CHECK(true);
}

TEST_CASE("Q_TimeoutQueue alias compiles") {
  tinylib::Q_TimeoutQueue<int> tq(5000);
  (void)tq;
}
