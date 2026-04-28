// 内存 KV 缓存示例：基于 tinylib::HashMapCompact
//
// 为了 demo，直接在堆内存上模拟一段后端存储并调用 create()。
// 生产场景中，这段内存一般由 tinylib::Shm 或 tinylib::Mmap 提供。
// 仅使用 tinylib + 标准库。

#include "tinylib_hashmap_compact.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

int main() {
  const size_t mem_size = 8 * 1024 * 1024;  // 8MB
  void* mem = std::malloc(mem_size);
  if (!mem) {
    std::cerr << "malloc failed\n";
    return 1;
  }
  std::memset(mem, 0, mem_size);

  try {
    tinylib::HashMapCompact cache;
    cache.initDataBlockSize(128, 1024, 1.2f);
    cache.create(mem, mem_size);

    std::vector<tinylib::HashMapCompact::BlockData> evicted;

    // Set
    for (int i = 0; i < 5; ++i) {
      std::string k = "user:" + std::to_string(i);
      std::string v = "profile-" + std::to_string(i);
      int rc = cache.set(k, v, /*bDirty=*/true, evicted);
      std::cout << "[set] k=" << k << " v=" << v << " rc=" << rc << "\n";
    }

    // Get
    for (int i = 0; i < 6; ++i) {
      std::string k = "user:" + std::to_string(i);
      std::string v;
      int rc = cache.get(k, v);
      if (rc == tinylib::HashMapCompact::RT_OK) {
        std::cout << "[get] k=" << k << " v=" << v << "\n";
      } else {
        std::cout << "[get] k=" << k << " miss, rc=" << rc << "\n";
      }
    }

    std::cout << "[stat] size=" << cache.size()
              << " dirty=" << cache.dirtyCount() << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    std::free(mem);
    return 2;
  }

  std::free(mem);
  return 0;
}
