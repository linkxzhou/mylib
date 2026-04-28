load("@rules_cc//cc:defs.bzl", "cc_binary")

package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "libco_echo_server",
    srcs = ["libco_echo_server.cpp"],
    copts = [
        "-std=c++17",
        "-O2",
        "-Wall",
    ],
    deps = select({
        "@platforms//os:linux": [
            "//common:common",
            "@libco//:libco",
        ],
        "//conditions:default": [
            "//common:common",
        ],
    }),
    target_compatible_with = select({
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)