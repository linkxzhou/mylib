#include "common/http_response.h"

#include <cassert>
#include <string>

int main() {
    http::Response ok = http::Response::ok("hello");
    std::string serialized = ok.serialize();
    assert(serialized.find("HTTP/1.1 200 OK\r\n") == 0);
    assert(serialized.find("Content-Type: text/plain\r\n") != std::string::npos);
    assert(serialized.find("Content-Length: 5\r\n") != std::string::npos);
    assert(serialized.find("\r\n\r\nhello") != std::string::npos);

    http::Response bad = http::Response::bad_request();
    serialized = bad.serialize();
    assert(serialized.find("HTTP/1.1 400 Bad Request\r\n") == 0);
    assert(serialized.find("Connection: close\r\n") != std::string::npos);

    return 0;
}
