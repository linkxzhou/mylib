load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

# === Shared dynamic libraries (wangle + folly + deps) ===

cc_import(name = "wangle_bin", shared_library = "lib/libwangle.dylib")
cc_import(name = "folly_bin", shared_library = "lib/libfolly.dylib")
cc_import(name = "glog_bin", shared_library = "lib/libglog.dylib")
cc_import(name = "gflags_bin", shared_library = "lib/libgflags.dylib")
cc_import(name = "fmt_bin", shared_library = "lib/libfmt.dylib")
cc_import(name = "double_conversion_bin", shared_library = "lib/libdouble-conversion.dylib")
cc_import(name = "event_bin", shared_library = "lib/libevent.dylib")
cc_import(name = "ssl_bin", shared_library = "lib/libssl.dylib")
cc_import(name = "crypto_bin", shared_library = "lib/libcrypto.dylib")
cc_import(name = "cares_bin", shared_library = "lib/libcares.dylib")
cc_import(name = "zstd_bin", shared_library = "lib/libzstd.dylib")
cc_import(name = "lz4_bin", shared_library = "lib/liblz4.dylib")
cc_import(name = "sodium_bin", shared_library = "lib/libsodium.dylib")
cc_import(name = "fizz_bin", shared_library = "lib/libfizz.dylib")
cc_import(name = "mvfst_bin", shared_library = "lib/libmvfst.dylib")

# === proxygen static libraries ===

cc_import(name = "proxygen_bin", static_library = "lib/libproxygen.a")
cc_import(name = "proxygen_httpserver_bin", static_library = "lib/libproxygen_httpserver.a")

# === Headers ===

_HFACE_DRUP = [
    "include/proxygen/**/*.h",
    "include/proxygen/**/*.hpp",
    "include/proxygen/**/*.ipp",
    "include/proxygen/**/*.inl",
]

_WHFACE_DRUP = [
    "include/wangle/**/*.h",
    "include/wangle/**/*.hpp",
]

_FFACE_DRUP = [
    "include/folly/**/*.h",
    "include/folly/**/*.hpp",
    "include/folly/**/*.ipp",
]

_GLOG_DRUP = [
    "include/glog/**/*.h",
]

_GFLAGS_DRUP = [
    "include/gflags/**/*.h",
]

_FMT_DRUP = [
    "include/fmt/**/*.h",
    "include/fmt/**/*.hpp",
]

_MISC_DRUP = [
    "include/event.h",
    "include/evutil.h",
    "include/double-conversion/**/*.h",
    "include/event2/**/*.h",
    "include/openssl/**/*.h",
    "include/boost/**/*.h",
    "include/boost/**/*.hpp",
    "include/boost/**/*.ipp",
    "include/boost/**/*.inl",
    "include/cares/**/*.h",
    "include/zstd/**/*.h",
    "include/lz4/**/*.h",
    "include/sodium/**/*.h",
    "include/fizz/**/*.h",
    "include/fizz/**/*.hpp",
    "include/mvfst/**/*.h",
    "include/mvfst/**/*.hpp",
    "include/quic/**/*.h",
    "include/quic/**/*.hpp",
]

# === wangle target (for wangle/BUILD) ===

cc_library(
    name = "wangle",
    hdrs = glob(
        _WHFACE_DRUP + _FFACE_DRUP + _GLOG_DRUP + _GFLAGS_DRUP + _FMT_DRUP + _MISC_DRUP,
        allow_empty = True,
    ),
    includes = ["include"],
    defines = [
        "GLOG_USE_GLOG_EXPORT",
        "GLOG_USE_GFLAGS",
        "FOLLY_NO_ALIGNED_NEW",
    ],
    deps = [
        ":wangle_bin",
        ":folly_bin",
        ":glog_bin",
        ":gflags_bin",
        ":fmt_bin",
        ":double_conversion_bin",
        ":event_bin",
        ":ssl_bin",
        ":crypto_bin",
        ":cares_bin",
        ":zstd_bin",
        ":lz4_bin",
        ":sodium_bin",
        ":fizz_bin",
        ":mvfst_bin",
    ],
    linkopts = [
        "-lpthread",
        "-ldl",
        "-lz",
    ],
)

# === proxygen target (for proxygen/BUILD) ===

cc_library(
    name = "proxygen",
    hdrs = glob(
        _HFACE_DRUP + _WHFACE_DRUP + _FFACE_DRUP + _GLOG_DRUP + _GFLAGS_DRUP + _FMT_DRUP + _MISC_DRUP,
        allow_empty = True,
    ),
    includes = ["include"],
    defines = [
        "GLOG_USE_GLOG_EXPORT",
        "GLOG_USE_GFLAGS",
        "FOLLY_NO_ALIGNED_NEW",
    ],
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
        ":cares_bin",
        ":zstd_bin",
        ":lz4_bin",
        ":sodium_bin",
        ":fizz_bin",
        ":mvfst_bin",
    ],
    linkopts = [
        "-lpthread",
        "-ldl",
        "-lz",
    ],
)
