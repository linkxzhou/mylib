#include "doctest.h"
#include "tinylib_hashmap.h"

#include <string>
#include <vector>

using tinylib::HashMap;

namespace {

std::vector<char> make_buffer(size_t size = 64 * 1024) {
  return std::vector<char>(size, 0);
}

void init_hashmap(HashMap& map, void* addr, size_t size) {
  map.initDataBlockSize(64, 256, 1.5f);
  map.initHashRadio(2.0f);
  map.create(addr, size);
}

} // namespace

TEST_CASE("HashMap: create and connect") {
  auto buffer = make_buffer();
  HashMap map;
  init_hashmap(map, buffer.data(), buffer.size());

  CHECK(map.size() == 0);
  CHECK(map.dirtyCount() == 0);
  CHECK(map.getHashCount() > 0);

  HashMap connected;
  connected.connect(buffer.data(), buffer.size());
  CHECK(connected.size() == 0);
  CHECK(connected.getHashCount() == map.getHashCount());
}

TEST_CASE("HashMap: set and get value") {
  auto buffer = make_buffer();
  HashMap map;
  init_hashmap(map, buffer.data(), buffer.size());

  std::vector<HashMap::BlockData> evicted;
  CHECK(map.set("k1", "v1", false, evicted) == HashMap::RT_OK);
  CHECK(evicted.empty());
  CHECK(map.size() == 1);
  CHECK(map.dirtyCount() == 0);

  std::string value;
  CHECK(map.get("k1", value) == HashMap::RT_OK);
  CHECK(value == "v1");
}

TEST_CASE("HashMap: only-key entry returns RT_ONLY_KEY") {
  auto buffer = make_buffer();
  HashMap map;
  init_hashmap(map, buffer.data(), buffer.size());

  std::vector<HashMap::BlockData> evicted;
  CHECK(map.set("key_only", evicted) == HashMap::RT_OK);
  CHECK(map.size() == 1);
  CHECK(map.onlyKeyCount() == 1);

  std::string value;
  CHECK(map.get("key_only", value) == HashMap::RT_ONLY_KEY);
}

TEST_CASE("HashMap: dirty state can be queried and cleared") {
  auto buffer = make_buffer();
  HashMap map;
  init_hashmap(map, buffer.data(), buffer.size());

  std::vector<HashMap::BlockData> evicted;
  CHECK(map.set("dirty_k", "dirty_v", true, evicted) == HashMap::RT_OK);
  CHECK(map.dirtyCount() == 1);
  CHECK(map.checkDirty("dirty_k") == HashMap::RT_DIRTY_DATA);

  CHECK(map.setClean("dirty_k") == HashMap::RT_OK);
  CHECK(map.dirtyCount() == 0);
  CHECK(map.checkDirty("dirty_k") == HashMap::RT_OK);
}

TEST_CASE("HashMap: delete returns previous data") {
  auto buffer = make_buffer();
  HashMap map;
  init_hashmap(map, buffer.data(), buffer.size());

  std::vector<HashMap::BlockData> evicted;
  CHECK(map.set("delete_k", "delete_v", false, evicted) == HashMap::RT_OK);
  CHECK(map.size() == 1);

  HashMap::BlockData deleted;
  CHECK(map.del("delete_k", deleted) == HashMap::RT_OK);
  CHECK(deleted._key == "delete_k");
  CHECK(deleted._value == "delete_v");
  CHECK(map.size() == 0);

  std::string value;
  CHECK(map.get("delete_k", value) == HashMap::RT_NO_DATA);
}

TEST_CASE("HashMap: find locates inserted key") {
  auto buffer = make_buffer();
  HashMap map;
  init_hashmap(map, buffer.data(), buffer.size());

  std::vector<HashMap::BlockData> evicted;
  CHECK(map.set("find_k", "find_v", false, evicted) == HashMap::RT_OK);

  auto it = map.find("find_k");
  REQUIRE(it != map.end());

  std::string key;
  std::string value;
  CHECK(it->get(key, value) == HashMap::RT_OK);
  CHECK(key == "find_k");
  CHECK(value == "find_v");
}

TEST_CASE("HashMap: desc is non-empty after create") {
  auto buffer = make_buffer();
  HashMap map;
  init_hashmap(map, buffer.data(), buffer.size());

  CHECK_FALSE(map.desc().empty());
}
