load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "boost_asio",
    hdrs = glob(
        [
            "include/boost/**/*.hpp",
            "include/boost/**/*.h",
            "include/boost/**/*.ipp",
            "include/boost/**/*.inl",
        ],
        allow_empty = True,
    ),
    includes = ["include"],
)
