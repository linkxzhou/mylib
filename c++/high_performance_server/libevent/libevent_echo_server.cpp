#include <event2/event.h>
#include <event2/buffer.h>
#include <event2/bufferevent.h>
#include <event2/listener.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <errno.h>
#include <string>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

static std::string build_response_body(const http::Request& request) {
    return std::string("libevent HTTP Server Response\n") +
           "Method: " + request.method + "\n" +
           "Path: " + request.path + "\n" +
           "Version: " + request.version + "\n\n" +
           "Request received successfully!";
}

static void write_response(struct bufferevent* bev, const http::Response& response) {
    std::string serialized = response.serialize();
    bufferevent_write(bev, serialized.data(), serialized.size());
}

static void echo_read_cb(struct bufferevent *bev, void *ctx) {
    (void)ctx;
    struct evbuffer *input = bufferevent_get_input(bev);
    size_t len = evbuffer_get_length(input);
    if (len == 0) return;

    char *data = (char*)malloc(len + 1);
    if (!data) {
        write_response(bev, http::Response::bad_request());
        return;
    }
    evbuffer_remove(input, data, len);
    data[len] = '\0';

    http::Request request;
    int parse_result = http::parse_request(data, len, request);
    if (parse_result == 1) {
        LOG_INFO("libevent %s %s", request.method.c_str(), request.path.c_str());
        write_response(bev, http::Response::ok(build_response_body(request)));
    } else if (parse_result < 0) {
        write_response(bev, http::Response::bad_request());
    }

    free(data);
}

static void echo_event_cb(struct bufferevent *bev, short events, void *ctx) {
    (void)ctx;
    if (events & BEV_EVENT_ERROR) {
        perror("Error from bufferevent");
    }
    if (events & (BEV_EVENT_EOF | BEV_EVENT_ERROR)) {
        bufferevent_free(bev);
    }
}

static void accept_conn_cb(struct evconnlistener *listener,
                           evutil_socket_t fd, struct sockaddr *address,
                           int socklen, void *ctx) {
    (void)address;
    (void)socklen;
    (void)ctx;
    struct event_base *base = evconnlistener_get_base(listener);
    struct bufferevent *bev = bufferevent_socket_new(base, fd, BEV_OPT_CLOSE_ON_FREE);
    bufferevent_setcb(bev, echo_read_cb, NULL, echo_event_cb, NULL);
    bufferevent_enable(bev, EV_READ | EV_WRITE);
}

static void accept_error_cb(struct evconnlistener *listener, void *ctx) {
    (void)ctx;
    struct event_base *base = evconnlistener_get_base(listener);
    int err = EVUTIL_SOCKET_ERROR();
    fprintf(stderr, "Got an error %d (%s) on the listener. Shutting down.\n",
            err, evutil_socket_error_to_string(err));
    event_base_loopexit(base, NULL);
}

int main() {
    server::Config config = server::Config::from_env();
    struct event_base *base;
    struct evconnlistener *listener;
    struct sockaddr_in sin;

    base = event_base_new();
    if (!base) {
        puts("Couldn't open event base");
        return 1;
    }

    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_ANY);
    sin.sin_port = htons(config.port);

    listener = evconnlistener_new_bind(base, accept_conn_cb, NULL,
                                       LEV_OPT_CLOSE_ON_FREE | LEV_OPT_REUSEABLE,
                                       -1, (struct sockaddr*)&sin, sizeof(sin));
    if (!listener) {
        perror("Couldn't create listener");
        return 1;
    }
    evconnlistener_set_error_cb(listener, accept_error_cb);

    LOG_INFO("libevent HTTP server listening on port %d", config.port);
    event_base_dispatch(base);
    return 0;
}
