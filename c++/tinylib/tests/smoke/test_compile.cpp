// 简单的编译测试文件
#include "tinylib_common.h"
#include "tinylib_config.h"
#include "tinylib_logger.h"
#include "tinylib_thread_pool.h"
#include "tinylib_file.h"
#include "tinylib_timeprovider.h"
#include "tinylib_exception.h"
#include "tinylib_autoptr.h"
#include "tinylib_lock.h"
#include "tinylib_monitor.h"
#include "tinylib_thread_mutex.h"
#include "tinylib_thread_cond.h"
#include "tinylib_thread.h"
#include "tinylib_thread_queue.h"

#include <iostream>

using namespace tinylib;

int main() {
    try {
        // 测试基本功能
        std::string test_str = Common::Trim("  hello world  ");
        std::cout << "Trim test: '" << test_str << "'" << std::endl;

        // 测试异常
        Exception ex("test exception");
        std::cout << "Exception test: " << ex.what() << std::endl;

        // 测试智能指针
        class TestHandle : public HandleBase {
        public:
            ~TestHandle() {}
        };

        AutoPtr<TestHandle> ptr(new TestHandle());
        if (ptr) {
            std::cout << "AutoPtr test: pointer is valid" << std::endl;
        }

        std::cout << "All tests passed!" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}