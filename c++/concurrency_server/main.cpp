// =============================================================================
// Concurrency Server — 23 种并发模型统一入口
// ---------------------------------------------------------------------------
// 用法:
//     ./server <model> [port]
// 例如:
//     ./server thread_pool 8080
// =============================================================================

#include <iostream>
#include <string>
#include <csignal>
#include "base/server_registry.h"

// 包含所有服务器实现
#include "servers/single_process_server.h"
#include "servers/multi_process_server.h"
#include "servers/multi_thread_server.h"
#include "servers/process_pool1_server.h"
#include "servers/process_pool2_server.h"
#include "servers/thread_pool_server.h"
#include "servers/leader_follower_server.h"
#include "servers/select_server.h"
#include "servers/poll_server.h"
#include "servers/epoll_server.h"
#include "servers/kqueue_server.h"
#include "servers/reactor_server.h"
#include "servers/coroutine_server.h"
#include "servers/event_loop_server.h"
#include "servers/work_stealing_server.h"
#include "servers/actor_server.h"
#include "servers/fiber_server.h"
#include "servers/producer_consumer_server.h"
#include "servers/half_sync_async_server.h"
#include "servers/proactor_server.h"
#include "servers/pipeline_server.h"
#include "servers/hybrid_server.h"

void print_usage() {
    std::cout << "Usage: ./server <model> [port]\n\n"
              << "Available models:\n";
    for (const auto& name : ServerRegistry::instance().list()) {
        std::cout << "  " << name << "\n";
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) { print_usage(); return 1; }

    std::string model = argv[1];
    int port = (argc >= 3) ? std::atoi(argv[2]) : 8080;

    auto server = ServerRegistry::instance().create(model, port);
    if (!server) {
        std::cerr << "Unknown model: " << model << "\n\n";
        print_usage();
        return 1;
    }

    std::cout << "Starting " << model << " server on port " << port
              << " (Ctrl+C to stop)" << std::endl;

    std::signal(SIGINT, [](int) {
        std::cout << "\nShutting down..." << std::endl;
        std::_Exit(0);
    });
    std::signal(SIGPIPE, SIG_IGN);

    return server->start() ? 0 : 1;
}
