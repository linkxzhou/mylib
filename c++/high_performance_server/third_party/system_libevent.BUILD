load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_import(
    name = "libevent_bin",
    shared_library = "lib/libevent.dylib",
)

cc_library(
    name = "libevent",
    hdrs = glob(["include/event2/**/*.h", "include/event2/*.h"]),
    includes = ["include"],
    deps = [":libevent_bin"],
)
