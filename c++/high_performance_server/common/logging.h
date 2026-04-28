#pragma once

#include <cstdio>
#include <ctime>

inline const char* log_now() {
    static char buf[32];
    std::time_t now = std::time(NULL);
    std::tm* tm_info = std::localtime(&now);
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", tm_info);
    return buf;
}

#define LOG_INFO(fmt, ...) std::fprintf(stdout, "[%s] [INFO] " fmt "\n", log_now(), ##__VA_ARGS__)
#define LOG_ERROR(fmt, ...) std::fprintf(stderr, "[%s] [ERROR] " fmt "\n", log_now(), ##__VA_ARGS__)
