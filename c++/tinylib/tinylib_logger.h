// Copyright (c) 2025 tinylib
//
// tc_logger.h - Asynchronous, leveled, rolling-file logging system.
//
// Two rolling strategies are provided:
//   - RollBySize  (RollBySize):  roll when file exceeds a size limit
//   - RollByTime  (RollByTime):  roll on calendar change (daily / hourly / …)
//
// Default output goes to std::cout if no path is configured.
//
// Thread safety: All public logger methods are thread-safe.
//
// Typical usage:
//   RollLogger log;
//   log.init("/var/log/myapp", 100 * 1024 * 1024, 5);
//   log.info() << "Server started" << std::endl;
//
// Async usage (recommended for production):
//   LoggerThreadGroup ltg;
//   ltg.Start(1);
//   log.setupThread(&ltg);   // or SetupThread(&ltg)

#pragma once

#include "tinylib_autoptr.h"
#include "tinylib_exception.h"
#include "tinylib_monitor.h"
#include "tinylib_thread.h"
#include "tinylib_thread_mutex.h"
#include "tinylib_thread_queue.h"
#include "tinylib_common.h"
#include "tinylib_file.h"
#include "tinylib_thread_pool.h"
#include "tinylib_timeprovider.h"

#include <cstdint>
#include <ctime>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <list>
#include <map>
#include <ostream>
#include <set>
#include <sstream>
#include <streambuf>
#include <string>
// Cross-platform thread-id helper.
// TINYLIB_GETTID() returns the kernel thread ID as a long.
#if defined(__linux__)
#  include <sys/syscall.h>
#  define TINYLIB_GETTID() static_cast<long>(syscall(SYS_gettid))
#elif defined(__APPLE__) || defined(__FreeBSD__)
#  include <pthread.h>
   namespace tinylib { namespace detail {
     inline long GetTid() {
       uint64_t tid = 0;
       pthread_threadid_np(nullptr, &tid);
       return static_cast<long>(tid);
     }
   }}  // namespace tinylib::detail
#  define TINYLIB_GETTID() (::tinylib::detail::GetTid())
#else
#  include <pthread.h>
#  define TINYLIB_GETTID() static_cast<long>(pthread_self())
#endif
#include <vector>

namespace tinylib {

// ---- Exceptions ----------------------------------------------------------------

/**
 * @brief Exception thrown by logger operations.
 */
struct LoggerException : public Exception {
  explicit LoggerException(const std::string& msg) : Exception(msg) {}
  LoggerException(const std::string& msg, int err) : Exception(msg, err) {}
  ~LoggerException() noexcept override = default;
};

// ---- Default log writer --------------------------------------------------------

/**
 * @brief Default log writer: writes all entries to an ostream.
 *
 * WriteT requirements: callable as void(std::ostream&, deque<pair<int,string>>).
 */
class DefaultLogWriter {
 public:
  void operator()(std::ostream& os,
                  const std::deque<std::pair<int, std::string>>& entries) {
    for (const auto& e : entries) {
      os << e.second;
    }
    os.flush();
  }
};

class LoggerThreadGroup;

// ---- LoggerRoll ----------------------------------------------------------------

/**
 * @brief Abstract base for log-rolling strategies.
 *
 * Subclasses implement Roll() to decide when/how to rotate log files.
 *
 * Thread safety: Thread-safe (internal mutex guards all mutable state).
 */
class LoggerRoll : public HandleBase {
 public:
  LoggerRoll() : thread_group_(nullptr) {}

  /**
   * @brief Write a batch of log entries (called by background thread).
   * @param entries Batch of (level, text) pairs to persist.
   */
  virtual void Roll(const std::deque<std::pair<int, std::string>>& entries) = 0;

  /** @brief Register this roller with a LoggerThreadGroup. */
  void SetupThread(LoggerThreadGroup* tg);

  /** @brief Deregister from the LoggerThreadGroup. */
  void UnsetupThread();

  /** @brief Enqueue a single log entry. */
  void Write(const std::pair<int, std::string>& entry);

  /** @brief Flush the queue to the underlying file now. */
  void Flush();

  /** @brief Enable per-thread dyeing (color tagging by thread id). */
  void EnableDyeing(bool enable, const std::string& key) {
    LockT<ThreadMutex> lock(dyeing_mutex_);
    if (enable) {
      thread_id_map_.insert({pthread_self(), key});
    } else {
      thread_id_map_.erase(pthread_self());
    }
    dyeing_flag_ = !thread_id_map_.empty();
  }

 protected:
  ThreadQueue<std::pair<int, std::string>> buffer_;
  ThreadMutex                              mutex_;
  LoggerThreadGroup*                       thread_group_;

  static bool                              dyeing_flag_;
  static ThreadMutex                       dyeing_mutex_;
  static std::map<pthread_t, std::string>  thread_id_map_;
};

using LoggerRollPtr = AutoPtr<LoggerRoll>;

// ---- LoggerThreadGroup ---------------------------------------------------------

/**
 * @brief Background thread pool that flushes registered loggers asynchronously.
 *
 * Thread safety: Thread-safe.
 */
class LoggerThreadGroup : public ThreadLock {
 public:
  LoggerThreadGroup();
  ~LoggerThreadGroup();

  /** @brief Start the flusher thread(s). @param n Number of threads. */
  void Start(size_t n);

  /** @brief Register a roller to be flushed by this group. */
  void RegisterLogger(LoggerRollPtr& logger);

  /** @brief Deregister a roller. */
  void UnregisterLogger(LoggerRollPtr& logger);

  /** @brief Force-flush all registered rollers. */
  void Flush();

 protected:
  void Run();

  struct PtrLess {
    bool operator()(const LoggerRollPtr& a, const LoggerRollPtr& b) const {
      return a.Get() < b.Get();
    }
  };
  using LoggerSet = std::set<LoggerRollPtr, PtrLess>;

  bool        terminate_;
  ThreadPool  thread_pool_;
  LoggerSet   loggers_;
};

// ---- LoggerBuffer / LoggerStream -----------------------------------------------

/**
 * @brief Stream buffer that forwards writes to a LoggerRoll.
 */
class LoggerBuffer : public std::basic_streambuf<char> {
 public:
  enum { kMaxBufferLength = 10 * 1024 * 1024 };  // 10 MB hard cap

  LoggerBuffer();
  LoggerBuffer(LoggerRollPtr roll, size_t buffer_len);
  ~LoggerBuffer();

  LoggerBuffer(const LoggerBuffer&) = delete;
  LoggerBuffer& operator=(const LoggerBuffer&) = delete;

 protected:
  void          Reserve(std::streamsize n);
  std::streamsize xsputn(const char_type* s, std::streamsize n) override;
  int_type       overflow(int_type c) override;
  int_type       underflow() override {
    return std::char_traits<char_type>::eof();
  }
  int sync() override;

  LoggerRollPtr   roll_;
  char*           buffer_;
  std::streamsize buffer_len_;
};

/**
 * @brief RAII log-line wrapper.
 *
 * Obtained from Logger::info() / debug() / warn() / error().
 * Flushes on destruction and releases the logger mutex.
 */
class LoggerStream {
 public:
  LoggerStream(std::ostream* stream, std::ostream* empty_stream,
               ThreadMutex& mutex)
      : stream_(stream), empty_stream_(empty_stream), mutex_(mutex) {}

  ~LoggerStream() {
    if (stream_) {
      stream_->flush();
      mutex_.unlock();
    }
  }

  // Non-copyable; movable.
  LoggerStream(const LoggerStream&) = delete;
  LoggerStream& operator=(const LoggerStream&) = delete;

  LoggerStream(LoggerStream&& o) noexcept
      : stream_(o.stream_), empty_stream_(o.empty_stream_), mutex_(o.mutex_) {
    o.stream_ = nullptr;
    o.empty_stream_ = nullptr;
  }

  template <typename T>
  LoggerStream& operator<<(const T& v) {
    if (stream_) *stream_ << v;
    return *this;
  }

  using StreamManip = std::ostream& (*)(std::ostream&);
  LoggerStream& operator<<(StreamManip f) {
    if (stream_) f(*stream_);
    return *this;
  }

  using IosManip = std::ios_base& (*)(std::ios_base&);
  LoggerStream& operator<<(IosManip f) {
    if (stream_) f(*stream_);
    return *this;
  }

  operator std::ostream&() {
    return stream_ ? *stream_ : *empty_stream_;
  }

 protected:
  std::ostream* stream_;
  std::ostream* empty_stream_;
  ThreadMutex&  mutex_;
};

// ---- RollWrapperInterface / RollWrapperBase ------------------------------------

class RollWrapperInterface {
 public:
  virtual ~RollWrapperInterface() = default;

  virtual LoggerStream info()       = 0;
  virtual LoggerStream debug()      = 0;
  virtual LoggerStream warn()       = 0;
  virtual LoggerStream error()      = 0;
  virtual LoggerStream any()        = 0;
  virtual LoggerStream log(int lvl) = 0;
  virtual void         Flush()      = 0;

  // Legacy lowercase alias
  void flush() { Flush(); }
};

template <typename RollT>
class RollWrapperBase : public RollWrapperInterface {
 public:
  using RollPtr = AutoPtr<RollT>;

  RollWrapperBase() { roll_ = new RollT; }

  /** @brief Register with a thread group for async flushing. */
  void SetupThread(LoggerThreadGroup* tg) {
    roll_->SetupThread(tg);
  }

  // Legacy lowercase aliases
  void setupThread(LoggerThreadGroup* tg)   { SetupThread(tg); }
  void unSetupThread()                      { UnsetupThread(); }

  /** @brief Deregister from the thread group. */
  void UnsetupThread() { roll_->UnsetupThread(); }

  /** @brief Access the underlying WriteT functor. */
  typename RollT::T& GetWriteT() { return roll_->GetWriteT(); }

  /** @brief Force a flush (called from Flush()). */
  void Flush() override { roll_->Flush(); }

  RollPtr& GetRoll() { return roll_; }

 protected:
  RollPtr roll_;
};

// ---- Logger (logger core) ----------------------------------------------------

/**
 * @brief Templated logger core: formats and dispatches log entries.
 *
 * @tparam WriteT      Log writer functor type (e.g. DefaultLogWriter).
 * @tparam RollPolicy  Rolling policy template (RollBySize / RollByTime).
 */
template <typename WriteT, template <class> class RollPolicy>
class Logger : public RollPolicy<WriteT>::RollWrapperI {
 public:
  /// Display flags
  enum {
    HAS_TIME  = 0x01,  ///< Show second-precision timestamp
    HAS_PID   = 0x02,  ///< Show thread id (gettid)
    HAS_LEVEL = 0x04,  ///< Show log level string
    HAS_MTIME = 0x08,  ///< Show millisecond-precision timestamp
  };

  /// Log levels (higher number = more verbose)
  enum class LogLevel : uint8_t {
    kNone  = 1,  ///< Suppress all output
    kError = 2,
    kWarn  = 3,
    kDebug = 4,
    kInfo  = 5,
  };

  // Backward-compatible integer constants (deprecated; prefer LogLevel enum class)
  static constexpr int NONE_LOG  = static_cast<int>(LogLevel::kNone);
  static constexpr int ERROR_LOG = static_cast<int>(LogLevel::kError);
  static constexpr int WARN_LOG  = static_cast<int>(LogLevel::kWarn);
  static constexpr int DEBUG_LOG = static_cast<int>(LogLevel::kDebug);
  static constexpr int INFO_LOG  = static_cast<int>(LogLevel::kInfo);

  static const std::string kLevelName[6];

  Logger()
      : flag_(HAS_TIME), level_(DEBUG_LOG),
        buffer_(LoggerRollPtr::DynamicCast(this->roll_), 1024),
        stream_(&buffer_),
        ebuffer_(this->roll_, 0),
        estream_(&ebuffer_),
        separator_("|"),
        square_bracket_(false) {}

  ~Logger() = default;

  // ---- Flag control -----------------------------------------------------------

  void ModFlag(int f, bool add = true) {
    if (add) flag_ |= f; else flag_ &= ~f;
  }
  bool HasFlag(int f) const { return (flag_ & f) != 0; }
  int  GetFlag()      const { return flag_; }

  // Legacy lowercase aliases
  void modFlag(int f, bool add = true) { ModFlag(f, add); }
  bool hasFlag(int f)            const { return HasFlag(f); }
  int  getFlag()                 const { return GetFlag(); }

  // ---- Level control ----------------------------------------------------------

  int  GetLogLevel()          const { return level_; }
  int  getLogLevel()          const { return level_; }

  int SetLogLevel(int lvl) {
    if (!IsValidLevel(lvl)) return -1;
    level_ = lvl;
    return 0;
  }
  int setLogLevel(int lvl) { return SetLogLevel(lvl); }

  /** @brief Set log level via enum class (preferred). */
  int SetLogLevel(LogLevel lvl) {
    return SetLogLevel(static_cast<int>(lvl));
  }

  int SetLogLevel(const std::string& lvl) {
    if (lvl == "ERROR") return SetLogLevel(ERROR_LOG);
    if (lvl == "WARN")  return SetLogLevel(WARN_LOG);
    if (lvl == "DEBUG") return SetLogLevel(DEBUG_LOG);
    if (lvl == "INFO")  return SetLogLevel(INFO_LOG);
    if (lvl == "NONE")  return SetLogLevel(NONE_LOG);
    return -1;
  }
  int setLogLevel(const std::string& lvl) { return SetLogLevel(lvl); }

  bool IsNeedLog(int lvl)                const { return lvl <= level_; }
  /** @brief Check via enum class (preferred). */
  bool IsNeedLog(LogLevel lvl)           const { return IsNeedLog(static_cast<int>(lvl)); }
  bool IsNeedLog(const std::string& lvl) const {
    if (lvl == "ERROR") return IsNeedLog(ERROR_LOG);
    if (lvl == "WARN")  return IsNeedLog(WARN_LOG);
    if (lvl == "DEBUG") return IsNeedLog(DEBUG_LOG);
    if (lvl == "INFO")  return IsNeedLog(INFO_LOG);
    if (lvl == "NONE")  return IsNeedLog(NONE_LOG);
    return true;
  }

  // ---- Formatting options -----------------------------------------------------

  void SetSeparator(const std::string& sep) { separator_ = sep; }
  void setSeparator(const std::string& sep) { SetSeparator(sep); }

  void EnableSquareBracket(bool b) { square_bracket_ = b; }
  void enableSqareWrapper(bool b)  { EnableSquareBracket(b); }

  // ---- Log-line methods -------------------------------------------------------

  LoggerStream info()        { return Stream(INFO_LOG); }
  LoggerStream debug()       { return Stream(DEBUG_LOG); }
  LoggerStream warn()        { return Stream(WARN_LOG); }
  LoggerStream error()       { return Stream(ERROR_LOG); }
  LoggerStream any()         { return Stream(0); }
  LoggerStream log(int lvl)  { return Stream(lvl); }

  // Legacy init forwarding (RollBySize)
  template <typename... Args>
  void init(Args&&... args) { this->roll_->init(std::forward<Args>(args)...); }

 protected:
  void Head(char* buf, int len, int lvl) {
    int n = 0;
    if (HasFlag(HAS_MTIME)) {
      struct timeval tv;
      TimeProvider::GetInstance()->GetNow(&tv);
      struct tm tt;
      localtime_r(&tv.tv_sec, &tt);
      const char* fmt = square_bracket_
          ? "[%04d-%02d-%02d %02d:%02d:%02d.%03ld]%s"
          :  "%04d-%02d-%02d %02d:%02d:%02d.%03ld%s";
      n += snprintf(buf + n, static_cast<size_t>(len - n), fmt,
                    tt.tm_year + 1900, tt.tm_mon + 1, tt.tm_mday,
                    tt.tm_hour, tt.tm_min, tt.tm_sec,
                    static_cast<long>(tv.tv_usec / 1000),
                    separator_.c_str());
    } else if (HasFlag(HAS_TIME)) {
      time_t t = TimeProvider::GetInstance()->GetNow();
      struct tm tt;
      localtime_r(&t, &tt);
      const char* fmt = square_bracket_
          ? "[%04d-%02d-%02d %02d:%02d:%02d]%s"
          :  "%04d-%02d-%02d %02d:%02d:%02d%s";
      n += snprintf(buf + n, static_cast<size_t>(len - n), fmt,
                    tt.tm_year + 1900, tt.tm_mon + 1, tt.tm_mday,
                    tt.tm_hour, tt.tm_min, tt.tm_sec,
                    separator_.c_str());
    }
    if (HasFlag(HAS_PID)) {
      n += snprintf(buf + n, static_cast<size_t>(len - n),
                    "%ld%s",
                    TINYLIB_GETTID(),
                    separator_.c_str());
    }
    if (HasFlag(HAS_LEVEL) && lvl > 0 &&
        lvl < static_cast<int>(sizeof(kLevelName) / sizeof(kLevelName[0]))) {
      n += snprintf(buf + n, static_cast<size_t>(len - n),
                    "%s%s",
                    kLevelName[lvl].c_str(), separator_.c_str());
    }
    (void)n;
  }

  LoggerStream Stream(int lvl) {
    std::ostream* ost = nullptr;
    if (lvl == 0 || lvl <= level_) {
      char hdr[128] = {'\0'};
      Head(hdr, static_cast<int>(sizeof(hdr)) - 1, lvl);
      mutex_.lock();
      ost = &stream_;
      stream_.clear();
      stream_ << hdr;
    }
    return LoggerStream(ost, &estream_, mutex_);
  }

  bool IsValidLevel(int lvl) const {
    return lvl == NONE_LOG || lvl == ERROR_LOG || lvl == WARN_LOG ||
           lvl == DEBUG_LOG || lvl == INFO_LOG;
  }

 protected:
  int           flag_;
  int           level_;
  LoggerBuffer  buffer_;
  std::ostream  stream_;
  LoggerBuffer  ebuffer_;
  std::ostream  estream_;
  ThreadMutex   mutex_;
  std::string   separator_;
  bool          square_bracket_;
};

template <typename WriteT, template <class> class RollPolicy>
const std::string Logger<WriteT, RollPolicy>::kLevelName[6] = {
    "", "", "ERROR", "WARN", "DEBUG", "INFO"};

// ---- Roll-by-size policy -------------------------------------------------------

/**
 * @brief Rolling strategy: rotate when file size exceeds a threshold.
 *
 * Thread safety: Thread-safe (internal mutex).
 */
template <typename WriteT>
class RollBySize : public LoggerRoll, public ThreadMutex {
 public:
  using T = WriteT;

  /**
   * @brief Logger wrapper exposing size-rolling configuration.
   */
  class RollWrapperI : public RollWrapperBase<RollBySize<WriteT>> {
   public:
    void init(const std::string& path, int max_size = 5000000,
              int max_num = 10) {
      this->roll_->Init(path, max_size, max_num);
    }

    std::string getPath()                       { return this->roll_->GetPath(); }
    void        setPath(const std::string& p)   { this->roll_->SetPath(p); }
    int         getMaxSize()                    { return this->roll_->GetMaxSize(); }
    void        setMaxSize(int s)               { this->roll_->SetMaxSize(s); }
    int         getMaxNum()                     { return this->roll_->GetMaxNum(); }
    void        setMaxNum(int n)                { this->roll_->SetMaxNum(n); }
  };

  RollBySize()
      : max_size_(5000000), max_num_(10), last_check_(time(nullptr)) {}

  ~RollBySize() override {
    if (of_.is_open()) of_.close();
  }

  void Init(const std::string& path, int max_size = 5000000, int max_num = 10) {
    LockT<ThreadMutex> lock(*this);
    path_     = path;
    max_size_ = max_size;
    max_num_  = max_num;
  }

  std::string GetPath()    { LockT<ThreadMutex> lk(*this); return path_; }
  void SetPath(const std::string& p) { LockT<ThreadMutex> lk(*this); path_ = p; }
  int  GetMaxSize()        { LockT<ThreadMutex> lk(*this); return max_size_; }
  void SetMaxSize(int s)   { LockT<ThreadMutex> lk(*this); max_size_ = s; }
  int  GetMaxNum()         { LockT<ThreadMutex> lk(*this); return max_num_; }
  void SetMaxNum(int n)    { LockT<ThreadMutex> lk(*this); max_num_ = n; }

  WriteT& GetWriteT() { return writer_; }

  void Roll(const std::deque<std::pair<int, std::string>>& entries) override {
    LockT<ThreadMutex> lock(*this);

    if (path_.empty()) {
      writer_(std::cout, entries);
      return;
    }

    time_t now = TimeProvider::GetInstance()->GetNow();
    time_t dt  = now - last_check_;

    if (dt > 5 || dt < 0) {
      last_check_ = now;
      of_.close();
    }

    if (!of_.is_open()) {
      std::string log_file = path_ + ".log";
      std::string dir = File::ExtractFilePath(path_);
      if (!File::IsFileExist(dir, S_IFDIR)) {
        File::MakeDirRecursive(dir);
      }
      of_.open(log_file.c_str(), std::ios::app);
      if (!of_) {
        writer_(of_, entries);
        throw LoggerException("[RollBySize] cannot open: " + log_file, errno);
      }
    }

    writer_(of_, entries);

    if (dt <= 5) return;

    if (of_.tellp() < static_cast<std::ostream::pos_type>(max_size_)) return;

    // Rotate: shift existing files
    std::string old = path_ + Common::ToString(max_num_ - 1) + ".log";
    if (access(old.c_str(), F_OK) == 0) {
      if (remove(old.c_str()) < 0) return;
    }

    for (int i = max_num_ - 2; i >= 0; --i) {
      std::string src = (i == 0)
          ? path_ + ".log"
          : path_ + Common::ToString(i) + ".log";
      if (access(src.c_str(), F_OK) == 0) {
        std::string dst = path_ + Common::ToString(i + 1) + ".log";
        rename(src.c_str(), dst.c_str());
      }
    }

    of_.close();
    of_.open((path_ + ".log").c_str(), std::ios::app);
    if (!of_) {
      throw LoggerException("[RollBySize] reopen failed: " + path_ + ".log",
                            errno);
    }
  }

 protected:
  std::string   path_;
  int           max_size_;
  int           max_num_;
  std::ofstream of_;
  WriteT        writer_;
  time_t        last_check_;
};

// ---- Roll-by-time policy -------------------------------------------------------

/**
 * @brief Rolling strategy: rotate on calendar period (default: daily).
 *
 * Thread safety: Thread-safe (internal mutex).
 */
template <typename WriteT>
class RollByTime : public LoggerRoll, public ThreadMutex {
 public:
  using T = WriteT;

  class RollWrapperI : public RollWrapperBase<RollByTime<WriteT>> {
   public:
    void init(const std::string& path, const std::string& fmt = "%Y%m%d",
              bool has_suffix = true, const std::string& concat = "_") {
      this->roll_->Init(path, fmt, has_suffix, concat);
    }
    std::string getPath()                          { return this->roll_->GetPath(); }
    void        setPath(const std::string& p)      { this->roll_->SetPath(p); }
    std::string getFormat()                        { return this->roll_->GetFormat(); }
    void        setFormat(const std::string& f)    { this->roll_->SetFormat(f); }
  };

  RollByTime()
      : has_suffix_(true), concat_("_"),
        last_check_(TimeProvider::GetInstance()->GetNow()) {}

  ~RollByTime() override {
    if (of_.is_open()) of_.close();
  }

  void Init(const std::string& path, const std::string& fmt = "%Y%m%d",
            bool has_suffix = true, const std::string& concat = "_") {
    LockT<ThreadMutex> lock(*this);
    path_       = path;
    format_     = fmt;
    has_suffix_ = has_suffix;
    concat_     = concat;
    time_t t = TimeProvider::GetInstance()->GetNow();
    current_period_ = Common::TmToString(*localtime(&t), format_);
  }

  std::string GetPath()   { LockT<ThreadMutex> lk(*this); return path_; }
  void SetPath(const std::string& p)  { LockT<ThreadMutex> lk(*this); path_ = p; }
  std::string GetFormat() { LockT<ThreadMutex> lk(*this); return format_; }
  void SetFormat(const std::string& f){ LockT<ThreadMutex> lk(*this); format_ = f; }

  WriteT& GetWriteT() { return writer_; }

  void Roll(const std::deque<std::pair<int, std::string>>& entries) override {
    LockT<ThreadMutex> lock(*this);

    if (path_.empty()) {
      writer_(std::cout, entries);
      return;
    }

    time_t now = TimeProvider::GetInstance()->GetNow();
    std::string period = Common::TmToString(*localtime(&now), format_);

    if (period != current_period_) {
      current_period_ = period;
      of_.close();
    }

    time_t dt = now - last_check_;
    if (dt > 10 || dt < 0) {
      last_check_ = now;
      of_.close();
    }

    if (!of_.is_open()) {
      std::string fname =
          path_ + concat_ + period + (has_suffix_ ? ".log" : "");
      std::string dir = File::ExtractFilePath(path_);
      if (!File::IsFileExist(dir, S_IFDIR)) {
        File::MakeDirRecursive(dir);
      }
      of_.open(fname.c_str(), std::ios::app);
      if (!of_) {
        writer_(of_, entries);
        throw LoggerException("[RollByTime] cannot open: " + fname, errno);
      }
    }

    writer_(of_, entries);
  }

 protected:
  std::string   path_;
  std::string   format_;
  std::string   current_period_;
  std::ofstream of_;
  WriteT        writer_;
  time_t        last_check_;
  bool          has_suffix_;
  std::string   concat_;
};

// ---- Public type aliases -------------------------------------------------------

using RollLogger = Logger<DefaultLogWriter, RollBySize>;
using DayLogger  = Logger<DefaultLogWriter, RollByTime>;

}  // namespace tinylib
