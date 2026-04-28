load("@rules_cc//cc:defs.bzl", "cc_binary")

package(default_visibility = ["//visibility:public"])

config_setting(
    name = "enable_seastar",
    values = {"define": "enable_seastar=true"},
)

cc_binary(
    name = "seastar_echo_server",
    srcs = select({
        ":enable_seastar": ["seastar_echo_server.cpp"],
        "//conditions:default": ["seastar_stub.cpp"],
    }),
    copts = [
        "-std=c++17",
        "-O2",
        "-Wall",
    ],
    deps = select({
        ":enable_seastar": [
            "//common:common",
            "@system_seastar//:seastar",
        ],
        "//conditions:default": [],
    }),
)
