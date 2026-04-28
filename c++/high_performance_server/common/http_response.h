#pragma once

#include <map>
#include <sstream>
#include <string>

namespace http {

struct Response {
    int status_code;
    std::string status_text;
    std::map<std::string, std::string> headers;
    std::string body;

    std::string serialize() const {
        std::ostringstream out;
        out << "HTTP/1.1 " << status_code << " " << status_text << "\r\n";
        for (std::map<std::string, std::string>::const_iterator it = headers.begin(); it != headers.end(); ++it) {
            out << it->first << ": " << it->second << "\r\n";
        }
        out << "Content-Length: " << body.size() << "\r\n\r\n";
        out << body;
        return out.str();
    }

    static Response ok(const std::string& body) {
        Response r;
        r.status_code = 200;
        r.status_text = "OK";
        r.body = body;
        r.headers["Content-Type"] = "text/plain";
        r.headers["Connection"] = "keep-alive";
        return r;
    }

    static Response bad_request() {
        Response r;
        r.status_code = 400;
        r.status_text = "Bad Request";
        r.body = "Bad Request";
        r.headers["Content-Type"] = "text/plain";
        r.headers["Connection"] = "close";
        return r;
    }
};

}  // namespace http
