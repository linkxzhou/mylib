#include <seastar/core/app-template.hh>
#include <seastar/core/reactor.hh>
#include <seastar/core/future.hh>
#include <seastar/core/do_with.hh>
#include <seastar/core/loop.hh>
#include <seastar/net/api.hh>
#include <seastar/core/sstring.hh>
#include <iostream>
#include <string>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

using namespace seastar;
using namespace net;

class http_server {
public:
    future<> listen(socket_address addr, int port) {
        listen_options lo;
        lo.reuse_address = true;
        _listener = seastar::listen(addr, lo);

        LOG_INFO("seastar HTTP server listening on port %d", port);

        return keep_doing([this] {
            return _listener.accept().then([this](accept_result ar) {
                auto conn = std::move(ar.connection);
                auto addr = std::move(ar.remote_address);
                (void)handle_connection(std::move(conn), addr).handle_exception(
                    [addr](std::exception_ptr ep) {
                        std::cerr << "Connection error from " << addr << ": " << ep << std::endl;
                    });
            });
        });
    }

private:
    future<> handle_connection(connected_socket conn, socket_address addr) {
        auto in = conn.input();
        auto out = conn.output();

        return do_with(std::move(in), std::move(out), sstring(), [addr](auto& in, auto& out, auto& buffer) {
            return repeat([addr, &in, &out, &buffer] {
                return in.read().then([addr, &out, &buffer](temporary_buffer<char> buf) {
                    if (buf.empty()) {
                        return make_ready_future<stop_iteration>(stop_iteration::yes);
                    }

                    buffer += sstring(buf.get(), buf.size());

                    http::Request request;
                    int parse_result = http::parse_request(buffer.data(), buffer.size(), request);
                    if (parse_result == 0) {
                        return make_ready_future<stop_iteration>(stop_iteration::no);
                    }

                    std::string response;
                    if (parse_result > 0) {
                        LOG_INFO("seastar %s %s", request.method.c_str(), request.path.c_str());
                        response = http::Response::ok(build_response_body(request)).serialize();
                    } else {
                        response = http::Response::bad_request().serialize();
                    }
                    buffer = sstring();

                    return out.write(response.data(), response.size())
                        .then([&out] { return out.flush(); })
                        .then([] { return make_ready_future<stop_iteration>(stop_iteration::no); });
                });
            });
        });
    }

    static std::string build_response_body(const http::Request& request) {
        return std::string("Seastar HTTP Server Response\n") +
               "Method: " + request.method + "\n" +
               "Path: " + request.path + "\n" +
               "Version: " + request.version + "\n\n" +
               "Request received successfully!";
    }

    server_socket _listener;
};

int main(int argc, char** argv) {
    app_template app;
    server::Config config = server::Config::from_env();

    return app.run(argc, argv, [&config] {
        return do_with(http_server(), [&config](http_server& server) {
            return server.listen(socket_address{ipv4_addr{config.host, static_cast<uint16_t>(config.port)}}, config.port)
                .handle_exception([](std::exception_ptr ep) {
                    std::cerr << "Server failed: " << ep << std::endl;
                    return make_exception_future<>(ep);
                });
        });
    });
}
