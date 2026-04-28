load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

# libco 静态库（macOS .dylib，Linux .so）
cc_import(
    name = "libco",
    static_library = "lib/libco.a",
)

# libco 共享库
cc_import(
    name = "libco_bin",
    shared_library = "lib/libco.so",
)

# folly
cc_import(
    name = "folly",
    shared_library = "lib/libfolly.so",
)

# glog
cc_import(
    name = "glog",
    shared_library = "lib/libglog.so",
)

# gflags
cc_import(
    name = "gflags",
    shared_library = "lib/libgflags.so",
)

# fmt
cc_import(
    name = "fmt",
    shared_library = "lib/libfmt.so",
)

# double-conversion
cc_import(
    name = "double_conversion",
    shared_library = "lib/libdouble-conversion.so",
)

# event（libevent 核心）
cc_import(
    name = "event",
    shared_library = "lib/libevent.so",
)

# ssl
cc_import(
    name = "ssl",
    shared_library = "lib/libssl.so",
)

# crypto
cc_import(
    name = "crypto",
    shared_library = "lib/libcrypto.so",
)

cc_library(
    name = "system_libco",
    hdrs = glob([
        "include/**/*.h",
        "include/**/*.hpp",
    ], allow_empty = True),
    includes = ["include"],
    deps = [
        ":libco",
        ":folly",
        ":glog",
        ":gflags",
        ":fmt",
        ":double_conversion",
        ":event",
        ":ssl",
        ":crypto",
    ],
    visibility = ["//visibility:public"],
)
