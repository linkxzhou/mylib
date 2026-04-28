#include <mongoose.h>
#include <cstdio>
#include <cstring>
#include <string>
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

static std::string build_response_body(const mg_http_message* hm) {
    return std::string("Mongoose HTTP Server Response\n") +
           "Method: " + std::string(hm->method.ptr, hm->method.len) + "\n" +
           "Path: " + std::string(hm->uri.ptr, hm->uri.len) + "\n\n" +
           "Request received successfully!";
}

static void ev_handler(struct mg_connection *c, int ev, void *ev_data, void *fn_data) {
    (void)fn_data;
    if (ev == MG_EV_ACCEPT) {
        LOG_INFO("mongoose accepted connection");
    } else if (ev == MG_EV_HTTP_MSG) {
        struct mg_http_message *hm = static_cast<struct mg_http_message *>(ev_data);
        LOG_INFO("mongoose %.*s %.*s", (int)hm->method.len, hm->method.ptr, (int)hm->uri.len, hm->uri.ptr);

        std::string response = http::Response::ok(build_response_body(hm)).serialize();
        mg_send(c, response.data(), response.size());
    } else if (ev == MG_EV_CLOSE) {
        LOG_INFO("mongoose connection closed");
    }
}

int main() {
    server::Config config = server::Config::from_env();

    struct mg_mgr mgr;
    mg_mgr_init(&mgr);

    char listen_addr[64];
    std::snprintf(listen_addr, sizeof(listen_addr), "http://%s:%d", config.host.c_str(), config.port);
    struct mg_connection *c = mg_http_listen(&mgr, listen_addr, ev_handler, NULL);

    if (c == NULL) {
        LOG_INFO("Failed to create HTTP listener on %s", listen_addr);
        return 1;
    }

    LOG_INFO("Mongoose HTTP server listening on %s", listen_addr);

    for (;;) {
        mg_mgr_poll(&mgr, 1000);
    }

    mg_mgr_free(&mgr);
    return 0;
}
