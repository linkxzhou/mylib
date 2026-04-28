#include "co_routine.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <string>
#include "common/http_parser.h"
#include "common/http_response.h"
#include "common/server_config.h"
#include "common/logging.h"

struct task_t {
    stCoRoutine_t *co;
    int fd;
};

static std::string build_response_body(const http::Request& request) {
    return std::string("libco HTTP Server Response\n") +
           "Method: " + request.method + "\n" +
           "Path: " + request.path + "\n" +
           "Version: " + request.version + "\n\n" +
           "Request received successfully!";
}

void *client_routine(void *arg) {
    co_enable_hook_sys();

    struct task_t *task = static_cast<struct task_t*>(arg);
    int fd = task->fd;
    std::string request_buffer;
    char buffer[4096];

    while (true) {
        int ret = read(fd, buffer, sizeof(buffer));
        if (ret <= 0) {
            if (ret < 0 && errno == EAGAIN) {
                continue;
            }
            break;
        }

        request_buffer.append(buffer, ret);

        http::Request request;
        int parse_result = http::parse_request(request_buffer.data(), request_buffer.size(), request);
        if (parse_result == 0) {
            continue;
        }

        std::string response;
        if (parse_result > 0) {
            LOG_INFO("libco %s %s", request.method.c_str(), request.path.c_str());
            response = http::Response::ok(build_response_body(request)).serialize();
        } else {
            response = http::Response::bad_request().serialize();
        }

        ssize_t written = write(fd, response.data(), response.size());
        if (written <= 0) {
            break;
        }
        request_buffer.clear();
    }

    close(fd);
    free(task);
    return NULL;
}

void *accept_routine(void *arg) {
    co_enable_hook_sys();

    int listen_fd = *(int*)arg;
    struct sockaddr_in client_addr;
    socklen_t client_len = sizeof(client_addr);

    while (true) {
        int client_fd = accept(listen_fd, (struct sockaddr*)&client_addr, &client_len);
        if (client_fd < 0) {
            if (errno == EAGAIN) {
                continue;
            }
            perror("accept");
            break;
        }

        LOG_INFO("libco accepted connection");

        struct task_t *task = static_cast<struct task_t*>(malloc(sizeof(struct task_t)));
        if (!task) {
            close(client_fd);
            continue;
        }
        task->fd = client_fd;
        task->co = NULL;

        co_create(&task->co, NULL, client_routine, task);
        co_resume(task->co);
    }

    return NULL;
}

int main() {
    server::Config config = server::Config::from_env();

    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        perror("socket");
        return 1;
    }

    int reuse = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    struct sockaddr_in server_addr;
    memset(&server_addr, 0, sizeof(server_addr));
    server_addr.sin_family = AF_INET;
    server_addr.sin_addr.s_addr = INADDR_ANY;
    server_addr.sin_port = htons(static_cast<uint16_t>(config.port));

    if (bind(listen_fd, (struct sockaddr*)&server_addr, sizeof(server_addr)) < 0) {
        perror("bind");
        close(listen_fd);
        return 1;
    }

    if (listen(listen_fd, config.backlog) < 0) {
        perror("listen");
        close(listen_fd);
        return 1;
    }

    fcntl(listen_fd, F_SETFL, O_NONBLOCK);

    stCoRoutine_t *accept_co;
    co_create(&accept_co, NULL, accept_routine, &listen_fd);
    co_resume(accept_co);

    LOG_INFO("libco HTTP server listening on port %d", config.port);
    co_eventloop(co_get_epoll_ct(), NULL, NULL);

    close(listen_fd);
    return 0;
}
