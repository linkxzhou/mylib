#include <uv.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

typedef struct {
    uv_write_t req;
    uv_buf_t buf;
} write_req_t;

static void free_write_req(uv_write_t *req) {
    write_req_t *wr = (write_req_t*) req;
    free(wr->buf.base);
    free(wr);
}

static void alloc_buffer(uv_handle_t *handle, size_t suggested_size, uv_buf_t *buf) {
    (void)handle;
    buf->base = (char*) malloc(suggested_size + 1);
    buf->len = suggested_size + 1;
}

static void on_close(uv_handle_t* handle) {
    free(handle);
}

static void write_response(uv_stream_t *client, const http::Response& response) {
    std::string serialized = response.serialize();
    char* response_copy = (char*)malloc(serialized.size() + 1);
    memcpy(response_copy, serialized.data(), serialized.size());
    response_copy[serialized.size()] = '\0';

    write_req_t *req = (write_req_t*) malloc(sizeof(write_req_t));
    req->buf = uv_buf_init(response_copy, serialized.size());
    uv_write((uv_write_t*) req, client, &req->buf, 1, [](uv_write_t *req, int status) {
        if (status) {
            fprintf(stderr, "Write error %s\n", uv_strerror(status));
        }
        free_write_req(req);
    });
}

static std::string build_response_body(const http::Request& request) {
    return std::string("libuv HTTP Server Response\n") +
           "Method: " + request.method + "\n" +
           "Path: " + request.path + "\n" +
           "Version: " + request.version + "\n\n" +
           "Request received successfully!";
}

static void echo_read(uv_stream_t *client, ssize_t nread, const uv_buf_t *buf) {
    if (nread > 0) {
        buf->base[nread] = '\0';
        http::Request request;
        int parse_result = http::parse_request(buf->base, (size_t)nread, request);
        if (parse_result == 1) {
            LOG_INFO("libuv %s %s", request.method.c_str(), request.path.c_str());
            write_response(client, http::Response::ok(build_response_body(request)));
        } else if (parse_result < 0) {
            write_response(client, http::Response::bad_request());
        }
    }

    if (nread < 0) {
        if (nread != UV_EOF) {
            fprintf(stderr, "Read error %s\n", uv_err_name(nread));
        }
        uv_close((uv_handle_t*) client, on_close);
    }

    free(buf->base);
}

static void on_new_connection(uv_stream_t *server, int status) {
    if (status < 0) {
        fprintf(stderr, "New connection error %s\n", uv_strerror(status));
        return;
    }

    uv_tcp_t *client = (uv_tcp_t*) malloc(sizeof(uv_tcp_t));
    uv_tcp_init(uv_default_loop(), client);

    if (uv_accept(server, (uv_stream_t*) client) == 0) {
        uv_read_start((uv_stream_t*) client, alloc_buffer, echo_read);
    } else {
        uv_close((uv_handle_t*) client, on_close);
    }
}

int main() {
    server::Config config = server::Config::from_env();
    uv_loop_t *loop = uv_default_loop();

    uv_tcp_t server;
    uv_tcp_init(loop, &server);

    struct sockaddr_in addr;
    uv_ip4_addr(config.host.c_str(), config.port, &addr);

    uv_tcp_bind(&server, (const struct sockaddr*)&addr, 0);
    int r = uv_listen((uv_stream_t*) &server, config.backlog, on_new_connection);
    if (r) {
        fprintf(stderr, "Listen error %s\n", uv_strerror(r));
        return 1;
    }

    LOG_INFO("libuv HTTP server listening on port %d", config.port);
    return uv_run(loop, UV_RUN_DEFAULT);
}
