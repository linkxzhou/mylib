// tests/unit/test_squeue.cpp
// Unit tests for q_squeue.h — SQueue (shared-memory circular queue).
#include "doctest.h"
#include "tinylib_squeue.h"

using tinylib::SQueue;

TEST_CASE("SQueue: basic push and pop") {
  size_t buf_size = 4096;
  std::vector<char> buffer(buf_size, 0);

  SQueue sq;
  sq.Create(buffer.data(), buf_size);

  CHECK(sq.Empty() == true);

  sq.Push("hello");
  CHECK(sq.Empty() == false);
  CHECK(sq.Size() == 1);

  std::string result;
  bool ret = sq.Pop(result);
  CHECK(ret == true);
  CHECK(result == "hello");
  CHECK(sq.Empty() == true);
}

TEST_CASE("SQueue: push/pop multiple items") {
  size_t buf_size = 4096;
  std::vector<char> buffer(buf_size, 0);

  SQueue sq;
  sq.Create(buffer.data(), buf_size);

  sq.Push("first");
  sq.Push("second");
  sq.Push("third");

  CHECK(sq.Size() == 3);

  std::string out;
  sq.Pop(out);
  CHECK(out == "first");
  sq.Pop(out);
  CHECK(out == "second");
  sq.Pop(out);
  CHECK(out == "third");
  CHECK(sq.Empty() == true);
}

TEST_CASE("SQueue: pop from empty queue returns false") {
  size_t buf_size = 4096;
  std::vector<char> buffer(buf_size, 0);

  SQueue sq;
  sq.Create(buffer.data(), buf_size);

  std::string out;
  bool ret = sq.Pop(out);
  CHECK(ret == false);
}

TEST_CASE("SQueue: Full returns true when queue is full") {
  size_t buf_size = 256;  // Small buffer
  std::vector<char> buffer(buf_size, 0);

  SQueue sq;
  sq.Create(buffer.data(), buf_size);

  // Push until full
  std::string data(50, 'X');
  while (!sq.Full(data.size())) {
    sq.Push(data);
  }
  CHECK(sq.Full(data.size()) == true);

  // Push should fail
  bool ret = sq.Push(data);
  CHECK(ret == false);
}

TEST_CASE("SQueue: Attach to existing queue") {
  size_t buf_size = 4096;
  std::vector<char> buffer(buf_size, 0);

  SQueue sq1;
  sq1.Create(buffer.data(), buf_size);
  sq1.Push("test_data");

  SQueue sq2;
  sq2.Attach(buffer.data(), buf_size);

  std::string out;
  sq2.Pop(out);
  CHECK(out == "test_data");
}

TEST_CASE("SQueue: Attach with wrong size throws") {
  size_t buf_size = 4096;
  std::vector<char> buffer(buf_size, 0);

  SQueue sq;
  sq.Create(buffer.data(), buf_size);

  SQueue sq2;
  CHECK_THROWS(sq2.Attach(buffer.data(), buf_size + 1));
}

TEST_CASE("SQueue: push empty string returns true") {
  size_t buf_size = 4096;
  std::vector<char> buffer(buf_size, 0);

  SQueue sq;
  sq.Create(buffer.data(), buf_size);

  bool ret = sq.Push("");
  CHECK(ret == true);
}

TEST_CASE("Q_SQueue alias compiles") {
  tinylib::Q_SQueue sq;
  (void)sq;
}
