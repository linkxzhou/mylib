load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_import(
    name = "wangle_bin",
    shared_library = "lib/libwangle.dylib",
)

cc_import(
    name = "folly_bin",
    shared_library = "lib/libfolly.dylib",
)

cc_import(
    name = "glog_bin",
    shared_library = "lib/libglog.dylib",
)

cc_import(
    name = "gflags_bin",
    shared_library = "lib/libgflags.dylib",
)

cc_import(
    name = "fmt_bin",
    shared_library = "lib/libfmt.dylib",
)

cc_import(
    name = "double_conversion_bin",
    shared_library = "lib/libdouble-conversion.dylib",
)

cc_import(
    name = "event_bin",
    shared_library = "lib/libevent.dylib",
)

cc_import(
    name = "ssl_bin",
    shared_library = "lib/libssl.dylib",
)

cc_import(
    name = "crypto_bin",
    shared_library = "lib/libcrypto.dylib",
)

cc_import(
    name = "proxygen_bin",
    static_library = "lib/libproxygen.a",
)

cc_import(
    name = "proxygen_httpserver_bin",
    static_library = "lib/libproxygen_httpserver.a",
)

cc_library(
    name = "proxygen",
    hdrs = glob([
        "include/proxygen/**/*.h",
        "include/proxygen/**/*.hpp",
        "include/proxygen/**/*.ipp",
        "include/proxygen/**/*.inl",
        "include/wangle/**/*.h",
        "include/wangle/**/*.hpp",
        "include/folly/**/*.h",
        "include/folly/**/*.hpp",
        "include/glog/**/*.h",
        "include/gflags/**/*.h",
        "include/fmt/**/*.h",
        "include/fmt/**/*.hpp",
        "include/double-conversion/**/*.h",
        "include/event2/**/*.h",
        "include/openssl/**/*.h",
        "include/boost/**/*.h",
        "include/boost/**/*.hpp",
        "include/boost/**/*.ipp",
        "include/boost/**/*.inl",
    ], allow_empty = True),
    includes = ["include"],
    deps = [
        ":proxygen_bin",
        ":proxygen_httpserver_bin",
        ":wangle_bin",
        ":folly_bin",
        ":glog_bin",
        ":gflags_bin",
        ":fmt_bin",
        ":double_conversion_bin",
        ":event_bin",
        ":ssl_bin",
        ":crypto_bin",
    ],
    linkopts = [
        "-lpthread",
        "-ldl",
        "-lz",
    ],
)
