#include "http.h"

#include <dlfcn.h>

#include <cstdio>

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
  if (a.ok) a.global_init(CURL_GLOBAL_DEFAULT);
  return a;
}

static size_t discard(char *, size_t s, size_t n, void *) { return s * n; }
}  // namespace curl

bool http_put(const std::string &url, const std::string &body, const std::string &content_type,
              const HttpOptions &opt, std::string *err) {
  using namespace curl;
  static Api api = load();  // one dlopen and one global init per process
  if (!api.ok) { if (err) *err = "libcurl not available"; return false; }

  CURL *h = api.easy_init();
  if (!h) { if (err) *err = "curl_easy_init failed"; return false; }

  slist *headers = api.slist_append(nullptr, ("Content-Type: " + content_type).c_str());
  headers = api.slist_append(headers, "Expect:");  // no 100-continue round trip
  if (!opt.auth_header.empty()) headers = api.slist_append(headers, opt.auth_header.c_str());

  api.easy_setopt(h, CURLOPT_URL, url.c_str());
  api.easy_setopt(h, CURLOPT_CUSTOMREQUEST, "PUT");
  api.easy_setopt(h, CURLOPT_POSTFIELDS, body.data());
  api.easy_setopt(h, CURLOPT_POSTFIELDSIZE, (long)body.size());
  api.easy_setopt(h, CURLOPT_HTTPHEADER, headers);
  api.easy_setopt(h, CURLOPT_NOSIGNAL, 1L);
  // Endpoints are in-cluster collectors. Never route them through an http_proxy the job may set.
  api.easy_setopt(h, CURLOPT_NOPROXY, "*");
  api.easy_setopt(h, CURLOPT_FAILONERROR, 1L);
  api.easy_setopt(h, CURLOPT_CONNECTTIMEOUT, opt.connect_timeout_s);
  api.easy_setopt(h, CURLOPT_TIMEOUT, opt.max_time_s);
  api.easy_setopt(h, CURLOPT_WRITEFUNCTION, &discard);
  api.easy_setopt(h, CURLOPT_WRITEDATA, nullptr);

  CURLcode rc = api.easy_perform(h);
  long status = 0;
  api.easy_getinfo(h, CURLINFO_RESPONSE_CODE, &status);
  bool ok = (rc == CURLE_OK) && status >= 200 && status < 300;
  if (!ok && err) {
    char b[160];
    snprintf(b, sizeof(b), "%s (http %ld)", api.easy_strerror(rc), status);
    *err = b;
  }
  api.slist_free_all(headers);
  api.easy_cleanup(h);
  return ok;
}

}  // namespace ext
