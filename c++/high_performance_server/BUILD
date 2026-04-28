package(default_visibility = ["//visibility:public"])

filegroup(
    name = "all_servers",
    srcs = [
        "//libevent:libevent_echo_server",
        "//libev:libev_echo_server",
        "//libuv:libuv_echo_server",
        "//boost_asio:boost_asio_echo_server",
        "//ace:ace_echo_server",
        "//seastar:seastar_echo_server",
        "//wangle:wangle_echo_server",
        "//proxygen:proxygen_echo_server",
        "//mongoose:mongoose_echo_server",
    ],
)

filegroup(
    name = "all_common_headers",
    srcs = ["//common:common"],
)

test_suite(
    name = "all_tests",
    tests = [
        "//common/tests:http_parser_test",
        "//common/tests:http_response_test",
    ],
)
