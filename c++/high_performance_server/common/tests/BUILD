load("@rules_cc//cc:defs.bzl", "cc_test")

package(default_visibility = ["//visibility:public"])

cc_test(
    name = "http_parser_test",
    srcs = ["http_parser_test.cpp"],
    deps = ["//common:common"],
)

cc_test(
    name = "http_response_test",
    srcs = ["http_response_test.cpp"],
    deps = ["//common:common"],
)
