#include "http.h"

#include <dlfcn.h>

#include <cstdio>
#include <memory>

namespace ext {

// libcurl ABI constants. They have been stable since libcurl 7.x. The headers are avoided on
// purpose so the build needs no curl-dev package.
namespace curl {
typedef void CURL;
typedef int CURLcode;
struct slist;
enum { CURLE_OK = 0 };
enum : long {
  CURL_GLOBAL_DEFAULT = 3,
  CURLOPT_WRITEDATA = 10001,
  CURLOPT_URL = 10002,
  CURLOPT_TIMEOUT = 13,
  CURLOPT_POSTFIELDS = 10015,
  CURLOPT_WRITEFUNCTION = 20011,
  CURLOPT_HTTPHEADER = 10023,
  CURLOPT_CUSTOMREQUEST = 10036,
  CURLOPT_FAILONERROR = 45,
  CURLOPT_POSTFIELDSIZE = 60,
  CURLOPT_CONNECTTIMEOUT = 78,
  CURLOPT_NOSIGNAL = 99,
  CURLOPT_NOPROXY = 10177,
  CURLINFO_RESPONSE_CODE = 0x200002,
};

// The libcurl functions the reporter calls. ok is true when every one of them was found.
struct Api {
  CURLcode (*global_init)(long) = nullptr;
  CURL *(*easy_init)(void) = nullptr;
  CURLcode (*easy_setopt)(CURL *, int, ...) = nullptr;
  CURLcode (*easy_perform)(CURL *) = nullptr;
  void (*easy_cleanup)(CURL *) = nullptr;
  CURLcode (*easy_getinfo)(CURL *, int, ...) = nullptr;
  const char *(*easy_strerror)(CURLcode) = nullptr;
  slist *(*slist_append)(slist *, const char *) = nullptr;
  void (*slist_free_all)(slist *) = nullptr;
  bool ok = false;
};

static Api load() {
  static const char *names[] = {"libcurl.so.4", "libcurl-gnutls.so.4", "libcurl-nss.so.4", "libcurl.so"};
  Api a;
  void *handle = nullptr;
  for (const char *n : names) {
    handle = dlopen(n, RTLD_NOW | RTLD_LOCAL);
    if (handle) break;
  }
  if (!handle) return a;
  a.ok = true;
#define SYM(f) if (!(a.f = reinterpret_cast<decltype(a.f)>(dlsym(handle, "curl_" #f)))) a.ok = false
  SYM(global_init); SYM(easy_init); SYM(easy_setopt); SYM(easy_perform); SYM(easy_cleanup);
  SYM(easy_getinfo); SYM(easy_strerror); SYM(slist_append); SYM(slist_free_all);
#undef SYM
  if (!a.ok || a.global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
    dlclose(handle);
    return {};
  }
  // Keep the library loaded for the lifetime of the cached function pointers.
  return a;
}

static size_t discard(char *, size_t s, size_t n, void *) { return s * n; }
}  // namespace curl

bool http_put(const std::string &url, const std::string &body, const std::string &content_type,
              const HttpOptions &opt, std::string *err) {
  using namespace curl;
  static Api api = load();  // one dlopen and one global init per process
  if (!api.ok) { if (err) *err = "libcurl not available"; return false; }

  // Destruction runs in reverse order, including on early returns and exceptions.
  std::unique_ptr<slist, decltype(api.slist_free_all)> headers(nullptr, api.slist_free_all);
  std::unique_ptr<CURL, decltype(api.easy_cleanup)> request(api.easy_init(), api.easy_cleanup);
  CURL *h = request.get();
  if (!h) { if (err) *err = "curl_easy_init failed"; return false; }

  auto append = [&](const char *line) {
    slist *next = api.slist_append(headers.get(), line);
    if (!next) return false;
    // The returned list includes the old nodes. Do not free them on reset.
    headers.release();
    headers.reset(next);
    return true;
  };
  if (!append(("Content-Type: " + content_type).c_str()) ||
      !append("Expect:") ||  // no 100-continue round trip
      (!opt.auth_header.empty() && !append(opt.auth_header.c_str()))) {
    if (err) *err = "curl_slist_append failed";
    return false;
  }

  CURLcode rc = CURLE_OK;
  auto set = [&](int option, auto value) {
    if (rc == CURLE_OK) rc = api.easy_setopt(h, option, value);
  };
  set(CURLOPT_URL, url.c_str());
  set(CURLOPT_CUSTOMREQUEST, "PUT");
  set(CURLOPT_POSTFIELDS, body.data());
  set(CURLOPT_POSTFIELDSIZE, (long)body.size());
  set(CURLOPT_HTTPHEADER, headers.get());
  set(CURLOPT_NOSIGNAL, 1L);
  // Endpoints are in-cluster collectors. Never route them through an http_proxy the job may set.
  set(CURLOPT_NOPROXY, "*");
  set(CURLOPT_FAILONERROR, 1L);
  set(CURLOPT_CONNECTTIMEOUT, opt.connect_timeout_s);
  set(CURLOPT_TIMEOUT, opt.max_time_s);
  set(CURLOPT_WRITEFUNCTION, &discard);
  set(CURLOPT_WRITEDATA, nullptr);

  long status = 0;
  if (rc == CURLE_OK) {
    rc = api.easy_perform(h);
    CURLcode info = api.easy_getinfo(h, CURLINFO_RESPONSE_CODE, &status);
    if (rc == CURLE_OK) rc = info;
  }
  bool ok = (rc == CURLE_OK) && status >= 200 && status < 300;
  if (!ok && err) {
    char b[160];
    snprintf(b, sizeof(b), "%s (http %ld)", api.easy_strerror(rc), status);
    *err = b;
  }
  return ok;
}

}  // namespace ext
