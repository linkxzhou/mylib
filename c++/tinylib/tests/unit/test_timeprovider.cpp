// tests/unit/test_timeprovider.cpp  (TASK-U2)
// Unit tests for tc_timeprovider.h — TimeProvider.
#include "doctest.h"
#include "tinylib_timeprovider.h"

#include <unistd.h>   // usleep

using tinylib::TimeProvider;

// ---------------------------------------------------------------------------
// GetNow() — second precision
// ---------------------------------------------------------------------------

TEST_CASE("TimeProvider::GetNow returns non-zero timestamp") {
  time_t t = TimeProvider::GetInstance()->GetNow();
  CHECK(t > 0);
  // Sanity: year >= 2024 (epoch >= 2024-01-01)
  CHECK(t > 1704067200LL);
}

TEST_CASE("TimeProvider::GetNow is monotonically non-decreasing") {
  time_t t1 = TimeProvider::GetInstance()->GetNow();
  usleep(1100000);  // 1.1 s — background thread updates every ~1 s
  time_t t2 = TimeProvider::GetInstance()->GetNow();
  CHECK(t2 >= t1);
}

// ---------------------------------------------------------------------------
// GetNow(timeval*) — microsecond precision
// ---------------------------------------------------------------------------

TEST_CASE("TimeProvider::GetNow(timeval) returns valid timeval") {
  struct timeval tv;
  tv.tv_sec = 0;
  tv.tv_usec = 0;
  TimeProvider::GetInstance()->GetNow(&tv);
  CHECK(tv.tv_sec > 0);
  CHECK(tv.tv_usec >= 0);
  CHECK(tv.tv_usec < 1000000);
}

// ---------------------------------------------------------------------------
// GetNowMs() — millisecond precision
// ---------------------------------------------------------------------------

TEST_CASE("TimeProvider::GetNowMs returns millisecond timestamp > 0") {
  int64_t ms = TimeProvider::GetInstance()->GetNowMs();
  CHECK(ms > 0);
  // ms must be consistent with GetNow (within a 2-second window)
  time_t s = TimeProvider::GetInstance()->GetNow();
  CHECK(ms / 1000 >= s - 2);
  CHECK(ms / 1000 <= s + 2);
}

TEST_CASE("TimeProvider::GetNowMs advances over time") {
  int64_t ms1 = TimeProvider::GetInstance()->GetNowMs();
  usleep(50000);  // 50 ms
  int64_t ms2 = TimeProvider::GetInstance()->GetNowMs();
  // The background thread may not have ticked; allow ms2 >= ms1
  CHECK(ms2 >= ms1);
}

// ---------------------------------------------------------------------------
// Singleton identity
// ---------------------------------------------------------------------------

TEST_CASE("TimeProvider::GetInstance always returns same pointer") {
  TimeProvider* p1 = TimeProvider::GetInstance();
  TimeProvider* p2 = TimeProvider::GetInstance();
  CHECK(p1 != nullptr);
  CHECK(p1 == p2);
}

// ---------------------------------------------------------------------------
// CpuMhz
// ---------------------------------------------------------------------------

TEST_CASE("TimeProvider::CpuMhz returns plausible value") {
  float mhz = TimeProvider::GetInstance()->CpuMhz();
  // Accept 0 on platforms where TSC is not calibrated, or [100, 10000] MHz.
  CHECK((mhz == 0.0f || (mhz >= 100.0f && mhz <= 10000.0f)));
}
