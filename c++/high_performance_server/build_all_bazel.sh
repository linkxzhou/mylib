#!/usr/bin/env bash
set -euo pipefail

CONFIG=""
TARGETS=("//...")

usage() {
    cat <<'EOF'
Usage: ./build_all_bazel.sh [--config=debug|release|asan|tsan|ubsan] [target...]

Examples:
  ./build_all_bazel.sh
  ./build_all_bazel.sh --config=release
  ./build_all_bazel.sh //libevent:libevent_echo_server
EOF
}

for arg in "$@"; do
    case "${arg}" in
        --help|-h)
            usage
            exit 0
            ;;
        --config=*)
            CONFIG="${arg}"
            ;;
        //*)
            if [[ "${TARGETS[*]}" == "//..." ]]; then
                TARGETS=()
            fi
            TARGETS+=("${arg}")
            ;;
        *)
            echo "Unknown argument: ${arg}" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! command -v bazel >/dev/null 2>&1; then
    echo "Error: Bazel is not installed. Visit: https://bazel.build/install" >&2
    exit 1
fi

echo "Using Bazel: $(bazel --version)"
echo "Targets: ${TARGETS[*]}"
if [[ -n "${CONFIG}" ]]; then
    echo "Config: ${CONFIG}"
fi

bazel build ${CONFIG} "${TARGETS[@]}"
bazel test ${CONFIG} //common/tests:all

echo "Build completed successfully."
