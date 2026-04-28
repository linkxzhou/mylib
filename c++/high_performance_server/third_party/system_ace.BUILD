load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_import(
    name = "ace_bin",
    shared_library = "lib/libACE.dylib",
)

cc_library(
    name = "ace",
    hdrs = glob(
        [
            "include/ace/**/*.h",
            "include/ace/*.h",
            "include/ace/**/*.inl",
            "include/ace/*.inl",
            "include/ace/**/*.ipp",
            "include/ace/*.ipp",
            "include/ace/**/*.cpp",
            "include/ace/*.cpp",
        ],
        allow_empty = True,
    ),
    includes = ["include"],
    deps = [":ace_bin"],
)
