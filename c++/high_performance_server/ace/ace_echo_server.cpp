#include "ace/Reactor.h"
#include "ace/SOCK_Acceptor.h"
#include "ace/SOCK_Stream.h"
#include "ace/INET_Addr.h"
#include "ace/Event_Handler.h"
#include "ace/Log_Msg.h"
#include <cstring>
#include <cstdio>
#include <string>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

class Echo_Handler : public ACE_Event_Handler {
public:
    explicit Echo_Handler(ACE_SOCK_Stream *stream) : stream_(stream) {}

    ~Echo_Handler() override {
        delete stream_;
    }

    ACE_HANDLE get_handle() const override {
        return stream_->get_handle();
    }

    int handle_input(ACE_HANDLE) override {
        char buffer[4096];
        ssize_t bytes_received = stream_->recv(buffer, sizeof(buffer));
        if (bytes_received <= 0) {
            LOG_INFO("ace client disconnected");
            return -1;
        }

        request_buffer_.append(buffer, bytes_received);

        http::Request request;
        int parse_result = http::parse_request(request_buffer_.data(), request_buffer_.size(), request);
        if (parse_result == 1) {
            LOG_INFO("ace %s %s", request.method.c_str(), request.path.c_str());
            std::string response = http::Response::ok(build_response_body(request)).serialize();
            stream_->send_n(response.data(), response.size());
            request_buffer_.clear();
        } else if (parse_result < 0) {
            std::string response = http::Response::bad_request().serialize();
            stream_->send_n(response.data(), response.size());
            request_buffer_.clear();
        }

        return 0;
    }

    int handle_close(ACE_HANDLE, ACE_Reactor_Mask) override {
        delete this;
        return 0;
    }

private:
    static std::string build_response_body(const http::Request& request) {
        return std::string("ACE HTTP Server Response\n") +
               "Method: " + request.method + "\n" +
               "Path: " + request.path + "\n" +
               "Version: " + request.version + "\n\n" +
               "Request received successfully!";
    }

    ACE_SOCK_Stream *stream_;
    std::string request_buffer_;
};

class Accept_Handler : public ACE_Event_Handler {
public:
    explicit Accept_Handler(const ACE_INET_Addr &addr) {
        if (acceptor_.open(addr, 1) == -1) {
            ACE_ERROR((LM_ERROR, "Failed to open acceptor\n"));
        }
    }

    ACE_HANDLE get_handle() const override {
        return acceptor_.get_handle();
    }

    int handle_input(ACE_HANDLE) override {
        ACE_SOCK_Stream *stream = new ACE_SOCK_Stream;
        ACE_INET_Addr client_addr;

        if (acceptor_.accept(*stream, &client_addr) == -1) {
            ACE_ERROR((LM_ERROR, "Failed to accept connection\n"));
            delete stream;
            return 0;
        }

        Echo_Handler *handler = new Echo_Handler(stream);
        if (ACE_Reactor::instance()->register_handler(handler, ACE_Event_Handler::READ_MASK) == -1) {
            ACE_ERROR((LM_ERROR, "Failed to register handler\n"));
            delete handler;
            return 0;
        }

        LOG_INFO("ace accepted connection");
        return 0;
    }

private:
    ACE_SOCK_Acceptor acceptor_;
};

int main() {
    server::Config config = server::Config::from_env();
    ACE_INET_Addr server_addr(config.port);
    Accept_Handler accept_handler(server_addr);

    if (ACE_Reactor::instance()->register_handler(&accept_handler, ACE_Event_Handler::ACCEPT_MASK) == -1) {
        ACE_ERROR_RETURN((LM_ERROR, "Failed to register accept handler\n"), 1);
    }

    LOG_INFO("ACE HTTP server listening on port %d", config.port);
    ACE_Reactor::instance()->run_reactor_event_loop();

    return 0;
}
