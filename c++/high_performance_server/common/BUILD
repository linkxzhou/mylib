load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "common",
    hdrs = [
        "http_parser.h",
        "http_response.h",
        "server_config.h",
        "logging.h",
        "signal_handler.h",
        "socket_utils.h",
    ],
    includes = ["."],
)
