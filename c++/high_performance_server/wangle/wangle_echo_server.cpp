#include <wangle/bootstrap/ServerBootstrap.h>
#include <wangle/channel/AsyncSocketHandler.h>
#include <wangle/codec/ByteToMessageDecoder.h>
#include <wangle/channel/EventBaseHandler.h>
#include <folly/io/IOBuf.h>
#include <sstream>
#include <string>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

using namespace wangle;
using namespace folly;

class HttpDecoder : public ByteToMessageDecoder<http::Request> {
public:
    bool decode(Context*, IOBufQueue& buf, http::Request& result, size_t&) override {
        auto data = buf.move();
        if (!data) {
            return false;
        }

        std::string request = data->moveToFbString().toStdString();
        int parse_result = http::parse_request(request.data(), request.size(), result);
        if (parse_result == 0) {
            buf.append(IOBuf::copyBuffer(request));
            return false;
        }
        return true;
    }
};

class HttpHandler : public HandlerAdapter<http::Request> {
public:
    void read(Context* ctx, http::Request req) override {
        LOG_INFO("wangle %s %s", req.method.c_str(), req.path.c_str());
        std::string response = http::Response::ok(build_response_body(req)).serialize();
        auto response_buf = IOBuf::copyBuffer(response);
        ctx->getTransport()->writeChain(nullptr, std::move(response_buf));
    }

    void readException(Context* ctx, exception_wrapper e) override {
        LOG_INFO("wangle client error: %s", e.what().c_str());
        std::string response = http::Response::bad_request().serialize();
        auto response_buf = IOBuf::copyBuffer(response);
        ctx->getTransport()->writeChain(nullptr, std::move(response_buf));
        close(ctx);
    }

private:
    static std::string build_response_body(const http::Request& req) {
        return std::string("Wangle HTTP Server Response\n") +
               "Method: " + req.method + "\n" +
               "Path: " + req.path + "\n" +
               "Version: " + req.version + "\n\n" +
               "Request received successfully!";
    }
};

class HttpPipelineFactory : public PipelineFactory<DefaultPipeline> {
public:
    DefaultPipeline::Ptr newPipeline(std::shared_ptr<AsyncTransportWrapper> sock) override {
        auto pipeline = DefaultPipeline::create();
        pipeline->addBack(AsyncSocketHandler(sock));
        pipeline->addBack(EventBaseHandler());
        pipeline->addBack(std::make_shared<HttpDecoder>());
        pipeline->addBack(std::make_shared<HttpHandler>());
        pipeline->finalize();
        return pipeline;
    }
};

int main() {
    server::Config config = server::Config::from_env();
    ServerBootstrap<DefaultPipeline> server;
    server.childPipeline(std::make_shared<HttpPipelineFactory>());
    server.bind(config.port);

    LOG_INFO("wangle HTTP server listening on port %d", config.port);
    server.waitForStop();
    return 0;
}
