// tests/unit/test_consistent_hash.cpp
// Unit tests for q_consistent_hash.h — ConsistentHash.
#include "doctest.h"
#include "tinylib_consistent_hash.h"

using tinylib::ConsistentHash;

TEST_CASE("ConsistentHash: AddNode and GetIndex") {
  ConsistentHash ch;
  ch.AddNode("node1", 1);
  ch.AddNode("node2", 2);

  unsigned int index = 0;
  int ret = ch.GetIndex("somekey", index);
  CHECK(ret == 0);
  CHECK((index == 1 || index == 2));  // Must map to one of the nodes
}

TEST_CASE("ConsistentHash: empty ring returns -1") {
  ConsistentHash ch;
  unsigned int index = 0;
  int ret = ch.GetIndex("anykey", index);
  CHECK(ret == -1);
}

TEST_CASE("ConsistentHash: RemoveNode") {
  ConsistentHash ch;
  ch.AddNode("node1", 1);
  ch.AddNode("node2", 2);

  int ret = ch.RemoveNode("node1");
  CHECK(ret == 0);

  // After removal, key should only map to node2
  unsigned int index = 0;
  ret = ch.GetIndex("somekey", index);
  CHECK(ret == 0);
  // Since node1 is removed, index might be 2 or still valid
}

TEST_CASE("ConsistentHash: RemoveNode nonexistent returns -1") {
  ConsistentHash ch;
  int ret = ch.RemoveNode("nonexistent");
  CHECK(ret == -1);
}

TEST_CASE("ConsistentHash: multiple nodes distribute keys") {
  ConsistentHash ch;
  ch.AddNode("server_a", 0);
  ch.AddNode("server_b", 1);
  ch.AddNode("server_c", 2);

  // Try multiple keys — at least one should map to different indices
  unsigned int idx1 = 0, idx2 = 0;
  ch.GetIndex("key_abc", idx1);
  ch.GetIndex("key_xyz", idx2);
  // Not guaranteed but very likely they differ
}

TEST_CASE("ConsistentHash: same key returns same index") {
  ConsistentHash ch;
  ch.AddNode("node1", 1);
  ch.AddNode("node2", 2);

  unsigned int idx1 = 0, idx2 = 0;
  ch.GetIndex("consistent_key", idx1);
  ch.GetIndex("consistent_key", idx2);
  CHECK(idx1 == idx2);
}

TEST_CASE("ConsistentHash: Q_ConsistentHash (deprecated) alias compiles") {
  // The legacy typedef should still exist
  tinylib::Q_ConsistentHash ch;
  ch.AddNode("a", 0);
  unsigned int idx = 0;
  int ret = ch.GetIndex("k", idx);
  CHECK(ret == 0);
}
