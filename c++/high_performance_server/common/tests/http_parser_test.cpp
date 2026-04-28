#include "common/http_parser.h"

#include <cassert>
#include <cstring>

int main() {
    const char* get_request = "GET /hello HTTP/1.1\r\nHost: localhost\r\n\r\n";
    http::Request req;
    assert(http::parse_request(get_request, std::strlen(get_request), req) == 1);
    assert(req.method == "GET");
    assert(req.path == "/hello");
    assert(req.version == "HTTP/1.1");
    assert(req.headers["Host"] == "localhost");

    const char* partial = "GET / HTTP/1.1\r\nHost: localhost\r\n";
    assert(http::parse_request(partial, std::strlen(partial), req) == 0);

    const char* invalid = "GET / HTTP/1.1\r\nBroken\r\n\r\n";
    assert(http::parse_request(invalid, std::strlen(invalid), req) == -1);

    const char* post = "POST /echo HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello";
    assert(http::parse_request(post, std::strlen(post), req) == 1);
    assert(req.body == "hello");

    return 0;
}
