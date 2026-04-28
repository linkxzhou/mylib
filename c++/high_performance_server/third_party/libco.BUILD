load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "libco",
    srcs = select({
        "@platforms//os:linux": [
            "co_epoll.cpp",
            "co_hook_sys_call.cpp",
            "co_routine.cpp",
            "coctx.cpp",
            "coctx_swap.S",
        ],
        "//conditions:default": [],
    }),
    hdrs = select({
        "@platforms//os:linux": [
            "co_epoll.h",
            "co_routine.h",
            "co_routine_inner.h",
            "co_routine_specific.h",
            "coctx.h",
        ],
        "//conditions:default": [],
    }),
    includes = ["."],
    copts = [
        "-std=c++17",
        "-O2",
        "-Wall",
        "-fPIC",
    ],
    linkopts = select({
        "@platforms//os:linux": ["-ldl"],
        "//conditions:default": [],
    }),
    target_compatible_with = select({
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
)