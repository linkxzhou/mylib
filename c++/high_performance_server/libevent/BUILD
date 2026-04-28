load("@rules_cc//cc:defs.bzl", "cc_binary")

package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "libevent_echo_server",
    srcs = ["libevent_echo_server.cpp"],
    copts = [
        "-std=c++17",
        "-O2",
        "-Wall",
    ],
    deps = [
        "//common:common",
        "@system_libevent//:libevent",
    ],
)
