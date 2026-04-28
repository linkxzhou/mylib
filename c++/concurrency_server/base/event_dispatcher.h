#ifndef EVENT_DISPATCHER_H
#define EVENT_DISPATCHER_H

#include "server_base.h"
#include <functional>
#include <map>
#include <vector>
#include <memory>
#include <sys/socket.h>
#include <errno.h>

// -----------------------------------------------------------------------------
// 事件类型枚举（位标志）
// -----------------------------------------------------------------------------
enum class EventType {
    READ    = 1,
    WRITE   = 2,
    ERROR   = 4,
    HANGUP  = 8,
    EDGE    = 16   // 边缘触发标志
};

// 位运算 —— C++11 兼容 constexpr
constexpr EventType operator|(EventType a, EventType b) {
    return static_cast<EventType>(static_cast<int>(a) | static_cast<int>(b));
}

constexpr EventType operator&(EventType a, EventType b) {
    return static_cast<EventType>(static_cast<int>(a) & static_cast<int>(b));
}

// 检查事件是否包含特定标志
inline bool has_event(EventType events, EventType flag) {
    return (static_cast<int>(events) & static_cast<int>(flag)) != 0;
}

// 事件回调函数类型
using EventCallback = std::function<void(int fd, EventType events)>;

// 事件结构体
struct Event {
    int fd;
    EventType events;
    EventCallback callback;

    Event() : fd(-1), events(static_cast<EventType>(0)), callback(nullptr) {}
    Event(int f, EventType e, EventCallback cb)
        : fd(f), events(e), callback(std::move(cb)) {}
};

// -----------------------------------------------------------------------------
// 事件分发器抽象基类
// -----------------------------------------------------------------------------
class EventDispatcher {
public:
    virtual ~EventDispatcher() = default;

    virtual bool add_event(int fd, EventType events, EventCallback callback) = 0;
    virtual bool modify_event(int fd, EventType events, EventCallback callback) = 0;
    virtual bool remove_event(int fd) = 0;
    virtual int  wait_events(int timeout_ms = -1) = 0;
    virtual void dispatch_events() = 0;
    virtual int  get_max_events() const = 0;
    virtual bool supports_edge_trigger() const = 0;
};

// -----------------------------------------------------------------------------
// 事件分发器工厂
// -----------------------------------------------------------------------------
class EventDispatcherFactory {
public:
    enum class Type {
        SELECT,
        POLL,
        EPOLL,
        KQUEUE,
        AUTO   // 自动选择最优实现
    };

    static std::unique_ptr<EventDispatcher> create(Type type, int max_events = 1024);
    static Type get_best_available();
    static bool is_available(Type type);
};

#endif // EVENT_DISPATCHER_H
