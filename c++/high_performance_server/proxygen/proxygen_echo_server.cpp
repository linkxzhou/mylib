#include <proxygen/httpserver/HTTPServer.h>
#include <proxygen/httpserver/RequestHandler.h>
#include <proxygen/httpserver/RequestHandlerFactory.h>
#include <proxygen/httpserver/ResponseBuilder.h>
#include <folly/Memory.h>
#include <folly/io/async/EventBaseManager.h>
#include <sstream>
#include <thread>
#include <unistd.h>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

using namespace proxygen;
using namespace folly;

class EchoHandler : public RequestHandler {
public:
    void onRequest(std::unique_ptr<HTTPMessage> headers) noexcept override {
        request_.method = headers->getMethodString();
        request_.path = headers->getPath();
        request_.version = headers->getVersionString();
        headers->getHeaders().forEach([this](const std::string& name, const std::string& value) {
            request_.headers[name] = value;
        });
    }

    void onBody(std::unique_ptr<IOBuf> body) noexcept override {
        if (body_) {
            body_->appendChain(std::move(body));
        } else {
            body_ = std::move(body);
        }
    }

    void onEOM() noexcept override {
        if (body_) {
            request_.body = body_->moveToFbString().toStdString();
        }
        LOG_INFO("proxygen %s %s", request_.method.c_str(), request_.path.c_str());
        ResponseBuilder(downstream_)
            .status(200, "OK")
            .header("Content-Type", "text/plain")
            .header("Connection", "keep-alive")
            .body(build_response_body(request_))
            .sendWithEOM();
    }

    void onUpgrade(UpgradeProtocol) noexcept override {}

    void requestComplete() noexcept override {
        delete this;
    }

    void onError(ProxygenError) noexcept override {
        ResponseBuilder(downstream_)
            .status(400, "Bad Request")
            .header("Content-Type", "text/plain")
            .header("Connection", "close")
            .body(::http::Response::bad_request().body)
            .sendWithEOM();
        delete this;
    }

private:
    static std::string build_response_body(const ::http::Request& request) {
        return std::string("Proxygen HTTP Server Response\n") +
               "Method: " + request.method + "\n" +
               "Path: " + request.path + "\n" +
               "Version: " + request.version + "\n\n" +
               "Request received successfully!";
    }

    ::http::Request request_;
    std::unique_ptr<IOBuf> body_;
};

class EchoHandlerFactory : public RequestHandlerFactory {
public:
    void onServerStart(folly::EventBase*) noexcept override {}
    void onServerStop() noexcept override {}
    RequestHandler* onRequest(RequestHandler*, HTTPMessage*) noexcept override {
        return new EchoHandler();
    }
};

int main() {
    server::Config config = server::Config::from_env();

    HTTPServerOptions options;
    options.threads = static_cast<size_t>(sysconf(_SC_NPROCESSORS_ONLN));
    options.idleTimeout = std::chrono::milliseconds(60000);
    options.shutdownOn = {SIGINT, SIGTERM};
    options.enableContentCompression = false;
    options.handlerFactories = RequestHandlerChain()
        .addThen<EchoHandlerFactory>()
        .build();

    std::vector<HTTPServer::IPConfig> IPs = {
        {SocketAddress(config.host, config.port, true), HTTPServer::Protocol::HTTP}
    };

    HTTPServer server(std::move(options));
    server.bind(IPs);

    std::thread t([&]() {
        server.start();
    });

    LOG_INFO("proxygen HTTP server listening on port %d", config.port);
    t.join();
    return 0;
}
