#include "tinylib_pack.h"
#include <iostream>
#include <string>

int main() {
    // 模拟序列化
    tinylib::PackIn pi;
    pi << "Add" << "10" << "20"; // 方法名+参数
    const std::string& buffer = pi.topacket();

    std::cout << "Serialized length: " << buffer.size() << " bytes.\n";

    // 模拟反序列化
    tinylib::PackOut po(buffer.data(), buffer.size());
    std::string method, arg1, arg2;
    po >> method >> arg1 >> arg2;

    std::cout << "Decoded: method=" << method 
              << ", arg1=" << arg1 
              << ", arg2=" << arg2 << "\n";

    return 0;
}
