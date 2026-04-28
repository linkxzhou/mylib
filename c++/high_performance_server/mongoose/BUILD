load("@rules_cc//cc:defs.bzl", "cc_binary")

package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "mongoose_echo_server",
    srcs = [
        "mongoose_echo_server.cpp",
    ],
    copts = [
        "-std=c++17",
        "-O2",
        "-Wall",
        "-DMG_ENABLE_LINES",
    ],
    deps = [
        "//common:common",
        "@mongoose//:mongoose",
    ],
)