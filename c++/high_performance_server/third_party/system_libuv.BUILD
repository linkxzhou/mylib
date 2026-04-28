load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_import(
    name = "libuv_bin",
    shared_library = "lib/libuv.dylib",
)

cc_library(
    name = "libuv",
    hdrs = glob(["include/uv/**/*.h", "include/uv*.h"]),
    includes = ["include"],
    deps = [":libuv_bin"],
)
