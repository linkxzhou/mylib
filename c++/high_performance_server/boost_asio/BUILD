load("@rules_cc//cc:defs.bzl", "cc_binary")

package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "boost_asio_echo_server",
    srcs = ["boost_asio_echo_server.cpp"],
    copts = [
        "-std=c++17",
        "-O2",
        "-Wall",
    ],
    deps = [
        "//common:common",
        "@system_boost//:boost_asio",
    ],
    linkopts = ["-lpthread"],
)
