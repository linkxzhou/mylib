# =============================================================================
# 多阶段构建：builder 阶段编译，runner 阶段运行
# =============================================================================

# ---- Builder ----
FROM gcc:12-alpine AS builder

WORKDIR /src
COPY . .

RUN apk add --no-cache make && \
    make clean && make

# ---- Runner ----
FROM alpine:3.18

RUN apk add --no-cache libstdc++

WORKDIR /app
COPY --from=builder /src/server .

EXPOSE 8080

# 默认模型可通过 docker run 的参数覆盖
ENTRYPOINT ["./server"]
CMD ["thread_pool", "8080"]
