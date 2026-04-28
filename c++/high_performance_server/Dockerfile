# 使用多阶段构建，使用 Ubuntu 22.04
FROM ubuntu:22.04 AS builder

# 安装构建依赖
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    libevent-dev \
    libev-dev \
    libuv1-dev \
    libboost-all-dev \
    libglog-dev \
    libgflags-dev \
    libfmt-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
RUN chmod +x build_all_bazel.sh && ./build_all_bazel.sh

# 运行阶段
FROM ubuntu:22.04
RUN apt-get update && apt-get install -y \
    libevent-2.1-7 \
    libev4 \
    libuv1 \
    libboost-system1.74.0 \
    libglog0v5 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/bazel-bin/ .

EXPOSE 8080
CMD ["./libevent/libevent_echo_server"]