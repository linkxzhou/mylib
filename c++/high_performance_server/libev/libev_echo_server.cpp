#include <ev.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <string>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

struct client_watcher {
    ev_io io;
    int fd;
};

static void write_response(int fd, const http::Response& response) {
    std::string serialized = response.serialize();
    send(fd, serialized.data(), serialized.size(), 0);
}

static std::string build_response_body(const http::Request& request) {
    return std::string("libev HTTP Server Response\n") +
           "Method: " + request.method + "\n" +
           "Path: " + request.path + "\n" +
           "Version: " + request.version + "\n\n" +
           "Request received successfully!";
}

static void client_cb(EV_P_ ev_io *w, int revents) {
    struct client_watcher *client = (struct client_watcher*)w;
    char buffer[4096];

    if (revents & EV_READ) {
        ssize_t nread = recv(client->fd, buffer, sizeof(buffer) - 1, 0);
        if (nread <= 0) {
            ev_io_stop(EV_A_ w);
            close(client->fd);
            free(client);
            return;
        }

        buffer[nread] = '\0';
        http::Request request;
        int parse_result = http::parse_request(buffer, (size_t)nread, request);
        if (parse_result == 1) {
            LOG_INFO("libev %s %s", request.method.c_str(), request.path.c_str());
            write_response(client->fd, http::Response::ok(build_response_body(request)));
        } else if (parse_result < 0) {
            write_response(client->fd, http::Response::bad_request());
        }
    }
}

static void accept_cb(EV_P_ ev_io *w, int revents) {
    (void)revents;
    struct sockaddr_in client_addr;
    socklen_t client_len = sizeof(client_addr);
    int client_fd = accept(w->fd, (struct sockaddr*)&client_addr, &client_len);
    if (client_fd < 0) {
        perror("accept");
        return;
    }

    fcntl(client_fd, F_SETFL, O_NONBLOCK);
    struct client_watcher *client = (struct client_watcher*)malloc(sizeof(struct client_watcher));
    if (!client) {
        close(client_fd);
        return;
    }
    client->fd = client_fd;
    ev_io_init(&client->io, client_cb, client_fd, EV_READ);
    ev_io_start(EV_A_ &client->io);
}

int main() {
    server::Config config = server::Config::from_env();
    struct ev_loop *loop = EV_DEFAULT;
    int listen_fd;
    struct sockaddr_in listen_addr;
    ev_io accept_watcher;

    listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        perror("socket");
        return 1;
    }

    int reuse = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    memset(&listen_addr, 0, sizeof(listen_addr));
    listen_addr.sin_family = AF_INET;
    listen_addr.sin_addr.s_addr = INADDR_ANY;
    listen_addr.sin_port = htons(config.port);

    if (bind(listen_fd, (struct sockaddr*)&listen_addr, sizeof(listen_addr)) < 0) {
        perror("bind");
        return 1;
    }

    if (listen(listen_fd, config.backlog) < 0) {
        perror("listen");
        return 1;
    }

    fcntl(listen_fd, F_SETFL, O_NONBLOCK);
    ev_io_init(&accept_watcher, accept_cb, listen_fd, EV_READ);
    ev_io_start(loop, &accept_watcher);

    LOG_INFO("libev HTTP server listening on port %d", config.port);
    ev_loop(loop, 0);
    return 0;
}
