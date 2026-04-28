#pragma once

#include <csignal>

namespace common {

inline volatile std::sig_atomic_t& running_flag() {
    static volatile std::sig_atomic_t flag = 1;
    return flag;
}

inline void handle_signal(int) {
    running_flag() = 0;
}

inline void install_signal_handlers() {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
}

inline bool is_running() {
    return running_flag() != 0;
}

}  // namespace common
