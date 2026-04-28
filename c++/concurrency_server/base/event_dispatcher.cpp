#include "event_dispatcher.h"
#include "select_dispatcher.h"
#include "poll_dispatcher.h"
#include "epoll_dispatcher.h"
#include "kqueue_dispatcher.h"
#include <stdexcept>
#include <iostream>

// =============================================================================
// EventDispatcherFactory 实现
// =============================================================================

std::unique_ptr<EventDispatcher> EventDispatcherFactory::create(Type type, int max_events) {
    switch (type) {
        case Type::SELECT:
            return std::unique_ptr<EventDispatcher>(new SelectDispatcher(max_events));

        case Type::POLL:
            return std::unique_ptr<EventDispatcher>(new PollDispatcher(max_events));

        case Type::EPOLL:
#ifdef __linux__
            return std::unique_ptr<EventDispatcher>(new EpollDispatcher(max_events));
#else
            throw std::runtime_error("Epoll not available on this platform");
#endif

        case Type::KQUEUE:
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
            return std::unique_ptr<EventDispatcher>(new KqueueDispatcher(max_events));
#else
            throw std::runtime_error("Kqueue not available on this platform");
#endif

        case Type::AUTO:
            return create(get_best_available(), max_events);

        default:
            throw std::invalid_argument("Unknown dispatcher type");
    }
}

EventDispatcherFactory::Type EventDispatcherFactory::get_best_available() {
#ifdef __linux__
    return Type::EPOLL;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    return Type::KQUEUE;
#else
    return Type::POLL;
#endif
}

bool EventDispatcherFactory::is_available(Type type) {
    switch (type) {
        case Type::SELECT:
        case Type::POLL:
            return true;

        case Type::EPOLL:
#ifdef __linux__
            return true;
#else
            return false;
#endif

        case Type::KQUEUE:
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
            return true;
#else
            return false;
#endif

        case Type::AUTO:
            return true;

        default:
            return false;
    }
}
