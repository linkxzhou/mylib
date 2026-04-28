// IPC 消息总线最小示例：
//   - 使用 tinylib::Shm 申请一段 System V 共享内存
//   - 使用 tinylib::MemQueue 在共享内存上维护一个 FIFO 队列
// 本进程内同时扮演 producer + consumer，演示 push/pop；
// 真实跨进程场景只需把相同的 shm key + size 传给另一进程即可（见 README）。

#include "tinylib_mem_queue.h"
#include "tinylib_shm.h"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  // 默认 4MB 共享内存，key 可通过参数指定
  key_t shm_key = (argc >= 2) ? static_cast<key_t>(std::atoi(argv[1])) : 0x5AFE;
  size_t shm_size = 4 * 1024 * 1024;

  try {
    // 使用默认构造 + init(...)：绕开三参构造未初始化成员的遗留问题。
    tinylib::Shm shm;
    shm.init(shm_size, shm_key, /*owner=*/true);
    void* addr = shm.getPointer();

    tinylib::MemQueue q;
    if (shm.iscreate()) {
      std::cout << "[bus] new shm, Create()\n";
      q.Create(addr, shm_size);
    } else {
      std::cout << "[bus] existing shm, Connect()\n";
      q.Connect(addr, shm_size);
    }

    // 生产
    for (int i = 0; i < 5; ++i) {
      std::string msg = "hello-" + std::to_string(i);
      if (!q.PushBack(msg)) {
        std::cerr << "[bus] push failed, queue full: " << msg << "\n";
        break;
      }
      std::cout << "[bus] push: " << msg << "\n";
    }

    // 消费
    std::string out;
    while (q.PopFront(out)) {
      std::cout << "[bus] pop : " << out << "\n";
    }

    // 清理：如果不想让 shm 残留，可显式 del()
    shm.del();
  } catch (const tinylib::Exception& e) {
    std::cerr << "[bus] error: " << e.what() << " (" << e.GetErrorCode() << ")\n";
    return 1;
  }
  return 0;
}
