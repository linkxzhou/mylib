#include "tinylib_config.h"
#include <iostream>
#include <fstream>

int main() {
    // 1. 创建示例配置文件
    std::ofstream ofs("config.conf");
    ofs << "<Server>\n"
        << "  IP = 127.0.0.1\n"
        << "  Port = 8080\n"
        << "</Server>\n";
    ofs.close();

    // 2. 使用 tinylib::Config 解析
    try {
        tinylib::Config cfg;
        cfg.ParseFile("config.conf");

        // 3. 读取参数
        std::string ip = cfg.Get("/Server<IP>", "127.0.0.1");
        std::string port = cfg.Get("/Server<Port>", "80");

        std::cout << "Config Loaded:\n";
        std::cout << "Server IP: " << ip << "\n";
        std::cout << "Server Port: " << port << "\n";
    } catch (const tinylib::ConfigException& e) {
        std::cerr << "Config Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
