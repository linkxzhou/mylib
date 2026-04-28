#include "tinylib_timeprovider.h"
#include <sys/time.h>

namespace tinylib {

// static members
ThreadLock       TimeProvider::thread_lock_;
TimeProviderPtr  TimeProvider::time_provider_ = TimeProviderPtr(nullptr);

TimeProvider* TimeProvider::GetInstance() {
  if (!time_provider_) {
    ThreadLock::Lock lock(thread_lock_);
    if (!time_provider_) {
      time_provider_ = new TimeProvider();
      time_provider_->Start();
    }
  }
  return time_provider_.Get();
}

TimeProvider::TimeProvider()
    : terminate_(false), use_tsc_(false), cpu_cycle_(0), buffer_index_(0) {
  memset(time_buffer_, 0, sizeof(time_buffer_));
  memset(tsc_buffer_, 0, sizeof(tsc_buffer_));
}

TimeProvider::~TimeProvider() {
  {
    ThreadLock::Lock lock(thread_lock_);
    terminate_ = true;
    thread_lock_.notify();
  }
  GetThreadControl().Join();
}

time_t TimeProvider::GetNow() {
  struct timeval tv;
  GetNow(&tv);
  return tv.tv_sec;
}

void TimeProvider::GetNow(timeval* tv) {
  int idx = buffer_index_;
  *tv = time_buffer_[idx];
  if (cpu_cycle_ != 0 && use_tsc_) {
    AddTimeOffset(*tv, idx);
  } else {
    ::gettimeofday(tv, nullptr);
  }
}

int64_t TimeProvider::GetNowMs() {
  struct timeval tv;
  GetNow(&tv);
  return tv.tv_sec * static_cast<int64_t>(1000) + tv.tv_usec / 1000;
}

float TimeProvider::CpuMhz() {
  if (cpu_cycle_ != 0) return 1.0f / cpu_cycle_;
  return 0.0f;
}

void TimeProvider::run() {
  while (!terminate_) {
    timeval& tt = time_buffer_[!buffer_index_];
    ::gettimeofday(&tt, nullptr);
    SetTsc(tt);
    buffer_index_ = !buffer_index_;

    ThreadLock::Lock lock(thread_lock_);
    thread_lock_.timedWait(800);
  }
}

// Helper: read TSC (x86 / x86_64 only; no-op on other arches)
static inline void rdtsc(uint32_t& low, uint32_t& high) {
#if defined(__x86_64__) || defined(__i386__)
  __asm__ volatile("rdtsc" : "=a"(low), "=d"(high));
#else
  low = 0; high = 0;
#endif
}

void TimeProvider::SetTsc(timeval& tt) {
  uint32_t low = 0, high = 0;
  rdtsc(low, high);
  uint64_t current_tsc = (static_cast<uint64_t>(high) << 32) | low;

  uint64_t& last_tsc = tsc_buffer_[!buffer_index_];
  timeval&  last_tt  = time_buffer_[buffer_index_];

  if (tsc_buffer_[buffer_index_] == 0 || tsc_buffer_[!buffer_index_] == 0) {
    cpu_cycle_ = 0;
    last_tsc   = current_tsc;
  } else {
    time_t sp = (tt.tv_sec - last_tt.tv_sec) * 1000000L
                + (tt.tv_usec - last_tt.tv_usec);
    cpu_cycle_ = static_cast<float>(sp) /
                 static_cast<float>(current_tsc - tsc_buffer_[buffer_index_]);
    last_tsc = current_tsc;
  }
}

void TimeProvider::AddTimeOffset(timeval& tt, const int& idx) {
  uint32_t low = 0, high = 0;
  rdtsc(low, high);
  uint64_t current_tsc = (static_cast<uint64_t>(high) << 32) | low;
  int64_t  delta  = static_cast<int64_t>(current_tsc - tsc_buffer_[idx]);
  time_t   offset = static_cast<time_t>(delta * cpu_cycle_);

  if (delta < -1000 || offset > 1000000) {
    use_tsc_ = false;
    ::gettimeofday(&tt, nullptr);
    return;
  }
  tt.tv_usec += offset;
  while (tt.tv_usec >= 1000000) {
    tt.tv_usec -= 1000000;
    tt.tv_sec++;
  }
}

}  // namespace tinylib
