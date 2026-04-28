# tinylib Makefile
# Usage:
#   make              build static library (default)
#   make test         build and run unit tests
#   make smoke        build and run legacy smoke tests
#   make asan         AddressSanitizer build of static lib
#   make tsan         ThreadSanitizer build + run unit tests
#   make format       clang-format all source files
#   make clean        remove all build artifacts

CXX     ?= g++
AR      ?= ar
PREFIX  ?= /usr/local

# --- Compiler flags ---
CXXFLAGS := -std=c++11 -g -O0 -fPIC -Wall -Wextra -Wno-unused-parameter \
            -pipe -fno-ident \
            -D_GNU_SOURCE -D_REENTRANT -DTIXML_USE_STL
INCLUDE  := -I.
LDFLAGS  := -pthread

# --- Sanitizer variants ---
ASAN_FLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer
TSAN_FLAGS := -fsanitize=thread -fno-omit-frame-pointer

# --- Platform detection ---
UNAME_S := $(shell uname -s)

# ---------------------------------------------------------------------------
# Source layout
# ---------------------------------------------------------------------------
ALL_CPP      := $(wildcard tinylib_*.cpp)
LINUX_ONLY   :=
BROKEN       :=

EXCLUDE_CPP  := $(BROKEN)
ifneq ($(UNAME_S),Linux)
  EXCLUDE_CPP += $(LINUX_ONLY)
endif

LIB_CPP := $(filter-out $(EXCLUDE_CPP),$(ALL_CPP))
LIB_OBJ := $(LIB_CPP:.cpp=.o)
TARGET  := libtinylib.a

ASAN_TARGET := libtinylib_asan.a
ASAN_OBJ    := $(LIB_CPP:.cpp=.asan.o)

# ---------------------------------------------------------------------------
# Unit tests (doctest)  —  tests/unit/
# ---------------------------------------------------------------------------
DOCTEST_INC   := $(CURDIR)/tests/third_party

TEST_UNIT_CPP := $(wildcard tests/unit/test_*.cpp)
TEST_UNIT_OBJ := $(TEST_UNIT_CPP:.cpp=.o)
TEST_MAIN     := tests/unit/main.cpp
TEST_MAIN_OBJ := $(TEST_MAIN:.cpp=.o)
TEST_ALL_OBJ  := $(TEST_UNIT_OBJ) $(TEST_MAIN_OBJ)
TEST_BIN      := tests/unit/run_tests
TEST_CXXFLAGS := $(CXXFLAGS) -I$(DOCTEST_INC)

# ---------------------------------------------------------------------------
# Smoke tests  —  tests/smoke/
# ---------------------------------------------------------------------------
SMOKE_COMPILE_SRC := tests/smoke/test_compile.cpp
SMOKE_FUNC_SRC    := tests/smoke/test_functionality.cpp
SMOKE_COMPILE_BIN := tests/smoke/test_compile
SMOKE_FUNC_BIN    := tests/smoke/test_functionality

# ---------------------------------------------------------------------------
# Phony targets
# ---------------------------------------------------------------------------
.PHONY: all lib test asan tsan smoke format install clean test-clean

all: lib

lib: $(TARGET)

$(TARGET): $(LIB_OBJ)
	$(AR) -rcs $@ $^
	@echo "Built $(TARGET) from $(words $(LIB_OBJ)) objects"

# Generic lib-source compile rule
$(LIB_OBJ): %.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDE) -c $< -o $@

# ASAN variant
$(ASAN_OBJ): %.asan.o: %.cpp
	$(CXX) $(CXXFLAGS) $(ASAN_FLAGS) $(INCLUDE) -c $< -o $@

# Unit-test compile rule
$(TEST_ALL_OBJ): tests/unit/%.o: tests/unit/%.cpp
	$(CXX) $(TEST_CXXFLAGS) $(INCLUDE) -c $< -o $@

# Smoke-test compile rules
tests/smoke/test_compile.o: $(SMOKE_COMPILE_SRC)
	$(CXX) $(CXXFLAGS) $(INCLUDE) -c $< -o $@

tests/smoke/test_functionality.o: $(SMOKE_FUNC_SRC)
	$(CXX) $(CXXFLAGS) $(INCLUDE) -c $< -o $@

# --- ASAN static lib ---
asan: $(ASAN_TARGET)

$(ASAN_TARGET): $(ASAN_OBJ)
	$(AR) -rcs $@ $^
	@echo "Built $(ASAN_TARGET)"

# --- ThreadSanitizer ---
tsan: CXXFLAGS += $(TSAN_FLAGS)
tsan: LDFLAGS  += $(TSAN_FLAGS)
tsan: clean $(TEST_BIN)
	./$(TEST_BIN)

# --- Unit tests (doctest) ---
test: $(TEST_BIN)
	./$(TEST_BIN)

$(TEST_BIN): $(TEST_ALL_OBJ) $(TARGET)
	$(CXX) -std=c++11 -I$(DOCTEST_INC) $(INCLUDE) $(TEST_UNIT_OBJ) $(TEST_MAIN_OBJ) \
	       -L. -ltinylib $(LDFLAGS) -o $@

# --- Smoke tests ---
smoke: $(SMOKE_COMPILE_BIN) $(SMOKE_FUNC_BIN)
	./$(SMOKE_COMPILE_BIN)
	./$(SMOKE_FUNC_BIN)

$(SMOKE_COMPILE_BIN): tests/smoke/test_compile.o $(TARGET)
	$(CXX) $(CXXFLAGS) $(INCLUDE) $< -L. -ltinylib $(LDFLAGS) -o $@

$(SMOKE_FUNC_BIN): tests/smoke/test_functionality.o $(TARGET)
	$(CXX) $(CXXFLAGS) $(INCLUDE) $< -L. -ltinylib $(LDFLAGS) -o $@

# --- Format ---
format:
	@which clang-format > /dev/null || (echo "clang-format not installed"; exit 1)
	clang-format -i tinylib_*.h tinylib_*.cpp tests/unit/*.cpp tests/smoke/*.cpp

# --- Install ---
install: $(TARGET)
	install -d $(PREFIX)/include/tinylib $(PREFIX)/lib
	install -m 644 tinylib_*.h $(PREFIX)/include/tinylib/
	install -m 644 $(TARGET) $(PREFIX)/lib/

# --- Clean ---
clean:
	rm -f $(LIB_OBJ) $(ASAN_OBJ) $(TARGET) $(ASAN_TARGET)
	rm -f tests/smoke/test_compile.o tests/smoke/test_functionality.o
	rm -f $(SMOKE_COMPILE_BIN) $(SMOKE_FUNC_BIN)
	rm -f $(TEST_ALL_OBJ) $(TEST_BIN)

test-clean:
	rm -f $(TEST_ALL_OBJ) $(TEST_BIN)
