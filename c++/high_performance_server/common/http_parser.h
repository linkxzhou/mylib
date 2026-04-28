#pragma once

#include <cstddef>
#include <map>
#include <sstream>
#include <string>

namespace http {

struct Request {
    std::string method;
    std::string path;
    std::string version;
    std::map<std::string, std::string> headers;
    std::string body;
};

inline int parse_request(const char* data, size_t len, Request& req) {
    if (!data || len == 0) return 0;
    std::string raw(data, len);
    size_t header_end = raw.find("\r\n\r\n");
    if (header_end == std::string::npos) return 0;

    std::istringstream stream(raw.substr(0, header_end));
    std::string request_line;
    if (!std::getline(stream, request_line)) return -1;
    if (!request_line.empty() && request_line[request_line.size() - 1] == '\r') {
        request_line.erase(request_line.size() - 1);
    }

    std::istringstream line_stream(request_line);
    if (!(line_stream >> req.method >> req.path >> req.version)) return -1;

    req.headers.clear();
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line[line.size() - 1] == '\r') {
            line.erase(line.size() - 1);
        }
        if (line.empty()) continue;
        size_t colon = line.find(':');
        if (colon == std::string::npos) return -1;
        std::string key = line.substr(0, colon);
        std::string value = line.substr(colon + 1);
        while (!value.empty() && (value[0] == ' ' || value[0] == '\t')) value.erase(0, 1);
        req.headers[key] = value;
    }

    size_t body_start = header_end + 4;
    size_t content_length = 0;
    std::map<std::string, std::string>::const_iterator it = req.headers.find("Content-Length");
    if (it != req.headers.end()) {
        std::istringstream content_length_stream(it->second);
        content_length_stream >> content_length;
        if (len < body_start + content_length) return 0;
    }
    req.body = raw.substr(body_start, content_length);
    return 1;
}

}  // namespace http
