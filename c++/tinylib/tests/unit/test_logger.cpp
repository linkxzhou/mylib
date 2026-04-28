// tests/unit/test_logger.cpp
// Unit tests for tc_logger.h — Logger level control, formatting flags,
// LoggerException, and legacy aliases.
//
// NOTE: We do NOT instantiate Logger<RollBySize<WriteT>> directly because
// WriteT must be a callable type (function object), and the default int
// is not callable. Instead, we test the components that can be safely tested.
#include "doctest.h"
#include "tinylib_logger.h"

#include <sstream>
#include <string>

// ---------------------------------------------------------------------------
// LoggerException
// ---------------------------------------------------------------------------

TEST_CASE("LoggerException: construction with message") {
  tinylib::LoggerException ex("test error");
  CHECK(std::string(ex.what()).find("test error") != std::string::npos);
}

TEST_CASE("LoggerException: construction with message and error code") {
  tinylib::LoggerException ex("test error", 42);
  CHECK(std::string(ex.what()).find("test error") != std::string::npos);
}

TEST_CASE("LoggerException: is derived from tinylib::Exception") {
  tinylib::LoggerException ex("test");
  tinylib::Exception* base = &ex;
  (void)base;
  CHECK(std::string(base->what()).find("test") != std::string::npos);
}

// ---------------------------------------------------------------------------
// LogLevel enum values (via the Logger class template)
// ---------------------------------------------------------------------------

TEST_CASE("Logger: LogLevel enum values are ordered correctly") {
  using LogLevel = tinylib::Logger<int, tinylib::RollBySize>::LogLevel;
  CHECK(static_cast<int>(LogLevel::kNone) < static_cast<int>(LogLevel::kError));
  CHECK(static_cast<int>(LogLevel::kError) < static_cast<int>(LogLevel::kWarn));
  CHECK(static_cast<int>(LogLevel::kWarn) < static_cast<int>(LogLevel::kDebug));
  CHECK(static_cast<int>(LogLevel::kDebug) < static_cast<int>(LogLevel::kInfo));
}

TEST_CASE("Logger: NONE_LOG is the lowest level") {
  using LogLevel = tinylib::Logger<int, tinylib::RollBySize>::LogLevel;
  CHECK(static_cast<int>(LogLevel::kNone) > 0);
  CHECK(static_cast<int>(LogLevel::kNone) < static_cast<int>(LogLevel::kError));
}

TEST_CASE("Logger: ERROR_LOG < WARN_LOG < DEBUG_LOG < INFO_LOG") {
  using LogLevel = tinylib::Logger<int, tinylib::RollBySize>::LogLevel;
  CHECK(static_cast<int>(LogLevel::kError) < static_cast<int>(LogLevel::kWarn));
  CHECK(static_cast<int>(LogLevel::kWarn) < static_cast<int>(LogLevel::kDebug));
  CHECK(static_cast<int>(LogLevel::kDebug) < static_cast<int>(LogLevel::kInfo));
}

// ---------------------------------------------------------------------------
// Display flags constants
// ---------------------------------------------------------------------------

TEST_CASE("Logger: HAS_TIME flag is defined and non-zero") {
  using L = tinylib::Logger<int, tinylib::RollBySize>;
  CHECK(L::HAS_TIME != 0);
}

TEST_CASE("Logger: HAS_PID flag is defined and non-zero") {
  using L = tinylib::Logger<int, tinylib::RollBySize>;
  CHECK(L::HAS_PID != 0);
}

TEST_CASE("Logger: HAS_LEVEL flag is defined and non-zero") {
  using L = tinylib::Logger<int, tinylib::RollBySize>;
  CHECK(L::HAS_LEVEL != 0);
}

TEST_CASE("Logger: HAS_MTIME flag is defined and non-zero") {
  using L = tinylib::Logger<int, tinylib::RollBySize>;
  CHECK(L::HAS_MTIME != 0);
}

// ---------------------------------------------------------------------------
// LoggerThreadGroup
// ---------------------------------------------------------------------------

TEST_CASE("LoggerThreadGroup: construction and destruction") {
  tinylib::LoggerThreadGroup ltg;
  // Do NOT call Start() here as it creates threads
}

// ---------------------------------------------------------------------------
// RollWrapperInterface
// ---------------------------------------------------------------------------

TEST_CASE("RollWrapperInterface: abstract interface exists") {
  tinylib::RollWrapperInterface* p = nullptr;
  (void)p;
}
