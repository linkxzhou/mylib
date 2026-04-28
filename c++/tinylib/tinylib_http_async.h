#pragma once

// Copyright (c) 2025 tinylib
//
// tc_http_async.h - Asynchronous HTTP request engine
//
// Provides HttpAsync: a thread-driven async HTTP client that uses an Epoller
// event loop to manage multiple in-flight HTTP requests concurrently.
//
// Usage example:
//   HttpAsync async;
//   async.SetTimeout(1000);
//   async.Start();
//   async.DoAsyncRequest(req, callback);
//   async.WaitForAllDone();
//   async.Terminate();
//
// Thread safety: NOT thread-safe for concurrent DoAsyncRequest calls
// (the Epoller is not thread-safe). Use external synchronization.

#include "tinylib_epoller.h"
#include "tinylib_http.h"
#include "tinylib_socket.h"
#include "tinylib_thread_pool.h"
#include "tinylib_timeout_queue.h"

namespace tinylib {

// ---- Exception -----------------------------------------------------------------

/**
 * @brief Exception for HttpAsync errors.
 */
struct HttpAsyncException : public Exception {
  explicit HttpAsyncException(const std::string &msg) : Exception(msg) {}
  HttpAsyncException(const std::string &msg, int err) : Exception(msg, err) {}
  ~HttpAsyncException() noexcept override = default;
};

// ---- HttpAsync -----------------------------------------------------------------

/**
 * @brief Asynchronous HTTP request engine.
 *
 * Runs a dedicated event-loop thread that uses Epoller (epoll on Linux,
 * kqueue on macOS) to manage multiple non-blocking HTTP connections.
 *
 * Users create RequestCallback subclasses to receive response/timeout/error
 * notifications. Callbacks execute on the HttpAsync event-loop thread.
 *
 * Lifecycle:
 *   1. Construct HttpAsync
 *   2. Optionally SetTimeout / SetProxyAddr / SetBindAddr
 *   3. Start() — launches the event-loop thread
 *   4. DoAsyncRequest() — submit requests
 *   5. WaitForAllDone() or Terminate()
 */
class HttpAsync : public Thread, public ThreadLock {
public:
  /**
   * @brief Abstract callback for async HTTP request results.
   *
   * Users must subclass and implement all virtual methods.
   * Instances are managed via RequestCallbackPtr (AutoPtr).
   */
  class RequestCallback : public HandleBase {
  public:
    virtual ~RequestCallback() = default;

    /**
     * @brief Called when a complete HTTP response is received.
     * @param remote_closed  True if the server closed the connection.
     * @param response       The parsed HTTP response.
     */
    virtual void OnResponse(bool remote_closed,
                            HttpResponse &response) = 0;

    /**
     * @brief Called each time HTTP headers are fully received.
     *
     * The response body may still be incomplete. Return false to
     * abort further reading (e.g. after inspecting Content-Length).
     *
     * @param response  Partially-received HTTP response (headers complete).
     * @return true to continue reading, false to close.
     */
    virtual bool OnReceive(HttpResponse &response) { return true; }

    /**
     * @brief Called when an error occurs.
     * @param error  Human-readable error description.
     */
    virtual void OnException(const std::string &error) = 0;

    /** @brief Called when the request times out. */
    virtual void OnTimeout() = 0;

    /** @brief Called when the connection is closed. */
    virtual void OnClose() = 0;
  };

  using RequestCallbackPtr = AutoPtr<RequestCallback>;

protected:
  /**
   * @brief Internal state for a single in-flight async request.
   */
  class AsyncRequest : public HandleBase {
  public:
    AsyncRequest(HttpRequest &http_request, RequestCallbackPtr &callback);
    ~AsyncRequest();

    int GetFd() { return socket_.GetFd(); }

    /// Initiate non-blocking connect (DNS resolved internally).
    int DoConnect();

    /// Initiate non-blocking connect to a pre-resolved address.
    int DoConnect(struct sockaddr *addr);

    /// Handle connection error.
    void DoException();

    /// Send the HTTP request.
    void DoRequest();

    /// Read and process the HTTP response.
    void DoReceive();

    /// Close the connection and notify callback.
    void DoClose();

    /// Notify callback of timeout.
    void Timeout();

    void SetUniqId(uint32_t id) { uniq_id_ = id; }
    uint32_t GetUniqId() const { return uniq_id_; }

    void SetHttpAsync(HttpAsync *async) { http_async_ = async; }

    /// Set the local address to bind before connecting.
    void SetBindAddr(const struct sockaddr *addr);

  protected:
    int Recv(void *buf, uint32_t len, uint32_t flag);
    int Send(const void *buf, uint32_t len, uint32_t flag);

  protected:
    HttpAsync           *http_async_ = nullptr;
    HttpResponse         http_response_;
    Socket               socket_;
    std::string          host_;
    uint32_t             port_ = 0;
    uint32_t             uniq_id_ = 0;
    std::string          request_buf_;
    std::string          response_buf_;
    RequestCallbackPtr   callback_;
    bool                 bind_addr_set_ = false;
    struct sockaddr      bind_addr_;
  };

  using AsyncRequestPtr = AutoPtr<AsyncRequest>;

public:
  using HttpQueueType = TimeoutQueue<AsyncRequestPtr>;

  HttpAsync();
  ~HttpAsync();

  /**
   * @brief Submit an asynchronous HTTP request.
   * @param http_request   The HTTP request to send.
   * @param callback       Callback to receive results.
   * @param use_proxy      If true, connect via the configured proxy.
   * @param addr           If non-null and use_proxy is false, connect to this address directly.
   * @return 0 on success, <0 on failure.
   */
  int DoAsyncRequest(HttpRequest &http_request, RequestCallbackPtr &callback,
                     bool use_proxy = false, struct sockaddr *addr = nullptr);

  /// Set proxy address (host + port).
  int SetProxyAddr(const char *host, uint16_t port);

  /// Set proxy address from string "host:port".
  int SetProxyAddr(const char *proxy_addr);

  /// Set local bind address (e.g. "192.168.1.2").
  int SetBindAddr(const char *bind_addr);

  /// Set proxy address from a sockaddr directly.
  void SetProxyAddr(const struct sockaddr *addr);

  /**
   * @brief Start the async event-loop thread(s).
   * @param thread_num  Number of worker threads (currently only 1 is used).
   */
  void Start(int thread_num = 1);

  /// Set the timeout for async requests (milliseconds).
  void SetTimeout(int millsecond) { timeout_queue_->SetTimeout(millsecond); }

  /**
   * @brief Block until all in-flight requests complete.
   * @param millsecond  Max wait time in ms, -1 = wait forever.
   */
  void WaitForAllDone(int millsecond = -1);

  /// Stop the event-loop thread.
  void Terminate();

protected:
  using AsyncProcessType = Functor<void, TL::TLMaker<AsyncRequestPtr, int>::Result>;

  /// Timeout handler (called by TimeoutQueue).
  static void OnTimeout(AsyncRequestPtr &ptr);

  /// Event dispatch handler.
  static void Process(AsyncRequestPtr &req, int events);

  /// Main event-loop thread function.
  void run() override;

  /// Remove a request by ID from the timeout queue.
  void Erase(uint32_t uniq_id);

  friend class AsyncRequest;

protected:
  ThreadPool          thread_pool_;
  HttpQueueType      *timeout_queue_ = nullptr;
  Epoller             epoller_;
  bool                terminate_ = false;
  struct sockaddr     proxy_addr_;
  struct sockaddr     bind_addr_;
  bool                bind_addr_set_ = false;
};

}  // namespace tinylib
