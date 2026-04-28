# =============================================================================
# Makefile —— C++ 并发服务器重构版
# =============================================================================

CXX       ?= c++
CXXSTD    ?= -std=c++11

# DEBUG=1 make  →  带 ASan/UBSan 的调试构建
ifdef DEBUG
CXXFLAGS  ?= $(CXXSTD) -Wall -Wextra -Wpedantic -g -O0 -pthread -I. -Ibase -Iservers \
             -fsanitize=address,undefined -fno-omit-frame-pointer
LDFLAGS   ?= -pthread -fsanitize=address,undefined
else
CXXFLAGS  ?= $(CXXSTD) -Wall -Wextra -Wpedantic -O2 -pthread -I. -Ibase -Iservers
LDFLAGS   ?= -pthread
endif

TARGET    := server
MAIN_SRC  := main.cpp
BASE_SRC  := base/event_dispatcher.cpp base/coroutine.cpp
OBJS      := $(MAIN_SRC:.cpp=.o) $(BASE_SRC:.cpp=.o)

.PHONY: all clean help bench test-all unit-test

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# ucontext 在 macOS ARM64 上与 -O2 不兼容，单独用 -O0 编译
base/coroutine.o: base/coroutine.cpp
	$(CXX) $(CXXSTD) -Wall -Wextra -Wpedantic -O0 -pthread -I. -Ibase -c $< -o $@

clean:
	rm -f $(TARGET) $(OBJS)

# 使用显式模型列表避免 Makefile 的 shell 函数语法问题
MODELS = single_process multi_process multi_thread process_pool1 process_pool2 thread_pool leader_follower select poll epoll kqueue reactor coroutine event_loop work_stealing actor fiber producer_consumer half_sync_async proactor pipeline hybrid

test-all: $(TARGET)
	@for m in $(MODELS); do \
		echo ">>> Testing model: $$m"; \
		./$(TARGET) $$m 8080 & srv_pid=$$!; \
		sleep 1; \
		curl -sI localhost:8080 | grep "200 OK" || { echo "Failed: $$m"; kill $$srv_pid; exit 1; }; \
		kill $$srv_pid; \
	done

unit-test: $(TARGET)
	$(CXX) $(CXXSTD) -Wall -Wextra -O0 -pthread -I. \
		tests/concurrency_test.cpp base/coroutine.cpp \
		-o tests/concurrency_test $(LDFLAGS)
	./tests/concurrency_test

bench: $(TARGET)
	@./$(TARGET) thread_pool 8080 & pid=$$!; sleep 1; \
	ab -n 100000 -c 1000 http://localhost:8080/ || true; kill $$pid

help:
	@echo "Targets:"
	@echo "  all              Build ./$(TARGET)"
	@echo "  clean            Remove artifacts"
	@echo "  test-all         Run smoke test for all models"
	@echo "  unit-test        Build and run unit tests (ThreadPool/BlockingQueue/Coroutine)"
	@echo "  bench            Benchmark thread_pool"
	@echo ""
	@echo "Variables:"
	@echo "  DEBUG=1          Enable ASan/UBSan debug build"
