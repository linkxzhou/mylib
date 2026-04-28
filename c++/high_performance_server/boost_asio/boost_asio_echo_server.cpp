#include <boost/asio.hpp>
#include <boost/bind/bind.hpp>
#include <iostream>
#include <memory>
#include <cstring>
#include <cstdio>
#include <string>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

using boost::asio::ip::tcp;

class session : public std::enable_shared_from_this<session> {
public:
    explicit session(boost::asio::io_context& io_context)
        : socket_(io_context) {}

    tcp::socket& socket() { return socket_; }

    void start() { do_read(); }

private:
    void do_read() {
        socket_.async_read_some(
            boost::asio::buffer(data_, max_length),
            boost::bind(&session::handle_read,
                        shared_from_this(),
                        boost::asio::placeholders::error,
                        boost::asio::placeholders::bytes_transferred));
    }

    void handle_read(const boost::system::error_code& error, size_t bytes_transferred) {
        if (error) return;

        data_[bytes_transferred] = '\0';
        request_buffer_.append(data_, bytes_transferred);

        http::Request request;
        int parse_result = http::parse_request(request_buffer_.data(), request_buffer_.size(), request);
        if (parse_result == 1) {
            LOG_INFO("boost_asio %s %s", request.method.c_str(), request.path.c_str());
            response_data_ = http::Response::ok(build_response_body(request)).serialize();
            request_buffer_.clear();
            boost::asio::async_write(
                socket_,
                boost::asio::buffer(response_data_),
                boost::bind(&session::handle_write,
                            shared_from_this(),
                            boost::asio::placeholders::error));
        } else if (parse_result < 0) {
            response_data_ = http::Response::bad_request().serialize();
            request_buffer_.clear();
            boost::asio::async_write(
                socket_,
                boost::asio::buffer(response_data_),
                boost::bind(&session::handle_write,
                            shared_from_this(),
                            boost::asio::placeholders::error));
        } else {
            do_read();
        }
    }

    void handle_write(const boost::system::error_code& error) {
        if (!error) do_read();
    }

    static std::string build_response_body(const http::Request& request) {
        return std::string("Boost.Asio HTTP Server Response\n") +
               "Method: " + request.method + "\n" +
               "Path: " + request.path + "\n" +
               "Version: " + request.version + "\n\n" +
               "Request received successfully!";
    }

    tcp::socket socket_;
    enum { max_length = 4096 };
    char data_[max_length + 1];
    std::string request_buffer_;
    std::string response_data_;
};

class asio_server {
public:
    asio_server(boost::asio::io_context& io_context, short port)
        : io_context_(io_context),
          acceptor_(io_context, tcp::endpoint(tcp::v4(), port)) {
        start_accept();
    }

private:
    void start_accept() {
        std::shared_ptr<session> new_session = std::make_shared<session>(io_context_);
        acceptor_.async_accept(
            new_session->socket(),
            boost::bind(&asio_server::handle_accept,
                        this,
                        new_session,
                        boost::asio::placeholders::error));
    }

    void handle_accept(std::shared_ptr<session> new_session,
                       const boost::system::error_code& error) {
        if (!error) {
            new_session->start();
        }
        start_accept();
    }

    boost::asio::io_context& io_context_;
    tcp::acceptor acceptor_;
};

int main() {
    try {
        server::Config config = server::Config::from_env();
        boost::asio::io_context io_context;
        asio_server s(io_context, static_cast<short>(config.port));
        LOG_INFO("Boost.Asio HTTP server listening on port %d", config.port);
        io_context.run();
    } catch (std::exception& e) {
        std::cerr << "Exception: " << e.what() << "\n";
    }

    return 0;
}
