load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_import(
    name = "seastar_bin",
    shared_library = "lib/libseastar.dylib",
)

cc_library(
    name = "seastar",
    hdrs = glob([
        "include/seastar/**/*.h",
        "include/seastar/**/*.hh",
        "include/seastar/**/*.inl",
        "include/seastar/**/*.ipp",
    ], allow_empty = True),
    includes = ["include"],
    deps = [":seastar_bin"],
    linkopts = [
        "-lboost_program_options",
        "-lboost_thread",
        "-lboost_filesystem",
        "-lfmt",
        "-lyaml-cpp",
    ],
)
