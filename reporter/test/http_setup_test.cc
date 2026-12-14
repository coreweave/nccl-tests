// Checks that http_put stops before the transfer when a libcurl setup step fails, and that it
// releases what it took. The libcurl functions are the fakes below, so nothing is sent.
// Usage: http_setup_test <ok|init|method|header>
#include <dlfcn.h>

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

static void *fake_dlopen(const char *, int);
static void *fake_dlsym(void *, const char *);
static int fake_dlclose(void *) { return 0; }
#define dlopen fake_dlopen
#define dlsym fake_dlsym
#define dlclose fake_dlclose
#include "http.cc"
#undef dlopen
#undef dlsym
#undef dlclose

namespace ext { namespace curl { struct slist { slist *next; }; } }
using namespace ext::curl;

static const char *mode = "";
static bool is(const char *m) { return strcmp(mode, m) == 0; }

static int lib, request;  // stand-ins for the library and the request handle
static slist nodes[3];
static int inits, open_requests, live_headers, sends;

static CURLcode global_init(long) { return is("init") ? 2 : CURLE_OK; }
static CURL *easy_init() { ++inits; ++open_requests; return &request; }
static void easy_cleanup(CURL *) { --open_requests; }
static CURLcode easy_setopt(CURL *, int option, ...) {
  return is("method") && option == CURLOPT_CUSTOMREQUEST ? 48 : CURLE_OK;
}
static CURLcode easy_perform(CURL *) { ++sends; return CURLE_OK; }
static CURLcode easy_getinfo(CURL *, int info, ...) {
  va_list ap;
  va_start(ap, info);
  *va_arg(ap, long *) = 200;
  va_end(ap);
  return CURLE_OK;
}
static const char *easy_strerror(CURLcode) { return "fake libcurl error"; }
static slist *slist_append(slist *head, const char *) {
  if (is("header") && live_headers == 2) return nullptr;  // the third line is the auth header
  slist *n = &nodes[live_headers++];
  n->next = nullptr;
  if (!head) return n;
  slist *tail = head;
  while (tail->next) tail = tail->next;
  tail->next = n;
  return head;
}
static void slist_free_all(slist *n) { for (; n; n = n->next) --live_headers; }

static void *fake_dlopen(const char *, int) { return &lib; }
static void *fake_dlsym(void *, const char *name) {
#define FAKE(f) if (!strcmp(name, "curl_" #f)) return reinterpret_cast<void *>(&f)
  FAKE(global_init); FAKE(easy_init); FAKE(easy_setopt); FAKE(easy_perform); FAKE(easy_cleanup);
  FAKE(easy_getinfo); FAKE(easy_strerror); FAKE(slist_append); FAKE(slist_free_all);
#undef FAKE
  return nullptr;
}

int main(int argc, char **argv) {
  if (argc > 1) mode = argv[1];
  ext::HttpOptions o;
  o.auth_header = "Authorization: Bearer x";
  std::string err;
  const bool ok = ext::http_put("http://unused.invalid/", "[]", "application/json", o, &err);
  // Only "ok" may send. Every mode must leave no request handle and no header behind.
  const bool want = is("ok");
  const bool pass = ok == want && sends == (want ? 1 : 0) && open_requests == 0 &&
                    live_headers == 0 && (want || !err.empty()) && !(is("init") && inits);
  if (!pass)
    fprintf(stderr, "FAIL %s: ok=%d sends=%d open_requests=%d live_headers=%d inits=%d err=%s\n",
            mode, ok, sends, open_requests, live_headers, inits, err.c_str());
  return pass ? 0 : 1;
}
