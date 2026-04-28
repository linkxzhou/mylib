#pragma once

#include <cstdlib>
#include <string>

namespace server {

struct Config {
    std::string host;
    int port;
    int backlog;
    bool reuse_addr;

    Config() : host("0.0.0.0"), port(8080), backlog(128), reuse_addr(true) {}

    static Config from_env() {
        Config c;
        const char* port_env = std::getenv("PORT");
        if (port_env) c.port = std::atoi(port_env);
        const char* host_env = std::getenv("HOST");
        if (host_env) c.host = host_env;
        return c;
    }
};

}  // namespace server
