// tests/unit/test_thread_queue.cpp
// Unit tests for q_thread_queue.h — ThreadQueue.
#include "doctest.h"
#include "tinylib_thread_queue.h"
#include <thread>
#include <string>

using tinylib::ThreadQueue;

TEST_CASE("ThreadQueue: basic push and pop") {
  ThreadQueue<int> q;
  q.PushBack(42);

  int val = 0;
  bool ret = q.PopFront(val, 0);
  CHECK(ret == true);
  CHECK(val == 42);
}

TEST_CASE("ThreadQueue: pop from empty queue returns false") {
  ThreadQueue<int> q;
  int val = 0;
  bool ret = q.PopFront(val, 0);
  CHECK(ret == false);
}

TEST_CASE("ThreadQueue: Size and Empty") {
  ThreadQueue<int> q;
  CHECK(q.Empty() == true);
  CHECK(q.Size() == 0);

  q.PushBack(1);
  q.PushBack(2);
  CHECK(q.Empty() == false);
  CHECK(q.Size() == 2);
}

TEST_CASE("ThreadQueue: Clear") {
  ThreadQueue<int> q;
  q.PushBack(1);
  q.PushBack(2);
  q.Clear();
  CHECK(q.Empty() == true);
  CHECK(q.Size() == 0);
}

TEST_CASE("ThreadQueue: PushFront") {
  ThreadQueue<int> q;
  q.PushBack(1);
  q.PushFront(2);

  int val = 0;
  q.PopFront(val, 0);
  CHECK(val == 2);  // PushFront adds to front
}

TEST_CASE("ThreadQueue: Swap") {
  ThreadQueue<int> q;
  q.PushBack(1);
  q.PushBack(2);

  std::deque<int> out;
  bool ret = q.Swap(out, 0);
  CHECK(ret == true);
  REQUIRE(out.size() == 2);
  CHECK(out[0] == 1);
  CHECK(out[1] == 2);
  CHECK(q.Empty() == true);
}

TEST_CASE("ThreadQueue: blocking pop with timeout") {
  ThreadQueue<int> q;
  int val = 0;
  // 100ms timeout on empty queue
  bool ret = q.PopFront(val, 100);
  CHECK(ret == false);
}

TEST_CASE("ThreadQueue: producer-consumer with threads") {
  ThreadQueue<int> q;
  const int count = 100;
  int sum = 0;

  std::thread producer([&]() {
    for (int i = 1; i <= count; i++) {
      q.PushBack(i);
    }
  });

  std::thread consumer([&]() {
    for (int i = 0; i < count;) {
      int val = 0;
      if (q.PopFront(val, 100)) {
        sum += val;
        i++;
      }
    }
  });

  producer.join();
  consumer.join();
  CHECK(sum == count * (count + 1) / 2);
}

TEST_CASE("Q_ThreadQueue alias compiles") {
  tinylib::Q_ThreadQueue<int> q;
  q.PushBack(1);
  (void)q;
}
