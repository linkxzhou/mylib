load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_import(
    name = "libev_bin",
    shared_library = "lib/libev.dylib",
)

cc_library(
    name = "libev",
    hdrs = ["include/ev.h"],
    includes = ["include"],
    deps = [":libev_bin"],
)
