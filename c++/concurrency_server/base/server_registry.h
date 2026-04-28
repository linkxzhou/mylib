#ifndef SERVER_REGISTRY_H
#define SERVER_REGISTRY_H

#include "base/server_base.h"
#include <map>
#include <string>
#include <functional>
#include <vector>
#include <memory>

class ServerRegistry {
public:
    using Factory = std::function<std::unique_ptr<ServerBase>(int port)>;

    static ServerRegistry& instance() {
        static ServerRegistry inst;
        return inst;
    }

    void register_model(const std::string& name, Factory f) {
        models_[name] = std::move(f);
    }

    std::unique_ptr<ServerBase> create(const std::string& name, int port) const {
        auto it = models_.find(name);
        return (it != models_.end()) ? it->second(port) : nullptr;
    }

    std::vector<std::string> list() const {
        std::vector<std::string> names;
        for (auto const& kv : models_) names.push_back(kv.first);
        return names;
    }

private:
    std::map<std::string, Factory> models_;
};

template <typename T>
struct ServerRegistrar {
    ServerRegistrar(const std::string& name) {
        ServerRegistry::instance().register_model(name, [](int port) {
            return std::unique_ptr<ServerBase>(new T(port));
        });
    }
};

#define REGISTER_SERVER(name, type) \
    static ServerRegistrar<type> registrar_##type(name)

#endif // SERVER_REGISTRY_H
