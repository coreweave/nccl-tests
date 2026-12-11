#include "config.h"

#include <netdb.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>

#include <cctype>
#include <chrono>
#include <fstream>
#include <future>
#include <memory>
#include <sstream>
#include <thread>

#include "util.h"

// Build-time defaults. The image build sets them. The library itself ships with none, so a
// build without them never reports unless the environment configures an endpoint.
#ifndef NCCL_TESTS_EXT_DEFAULT_HOSTS
#define NCCL_TESTS_EXT_DEFAULT_HOSTS ""
#endif
#ifndef NCCL_TESTS_EXT_SKIP_NAMESPACES
#define NCCL_TESTS_EXT_SKIP_NAMESPACES ""
#endif
#ifndef NCCL_TESTS_EXT_ARTIFACT_HOSTS
#define NCCL_TESTS_EXT_ARTIFACT_HOSTS ""
#endif

namespace ext {

// The fork already filters the environment it hands to nccl_tests_ext_init (reportableEnv in
// src/util.cu), with the same rules it applies to its JSON output. The reporter filters again
// on purpose: it records a narrower set of prefixes than the fork passes through (no SLURM_*,
// NVIDIA_*, NV_* or LD_*), it must stay safe under a fork pin that passes envp unfiltered, and
// the same credential rules protect anything else the reporter sends. The name parts and value
// prefixes below mirror the fork's SENSITIVE_ENV_NAME_PARTS and SECRET_VALUE_PREFIXES; keep them
// in sync with util.cu, adding to both. The reporter may be stricter (it also drops USER).

// Environment variables are recorded by name prefix. These prefixes cover the libraries that
// decide how NCCL moves data. Nothing outside them is read.
static const char *const kRecordedPrefixes[] = {
    "NCCL_", "UCX_", "UCC_", "HCOLL_", "SHARP_",
    "OMPI_", "OPAL_", "PRTE_", "PMIX_", "PMI_", "MPICH_", "I_MPI_",
    "CUDA_", "GDRCOPY_", "MLX5_", "RDMAV_", "IBV_",
};

// A name containing one of these parts holds a credential or an identity and is dropped,
// unless it also contains an exempt part. InfiniBand partition keys are settings, not secrets.
static const char *const kSensitiveNameParts[] = {
    "KEY", "TOKEN", "SECRET", "PASS", "PWD", "CRED", "AUTH", "PRIVATE", "SIGNING", "SIGNATURE",
    "HMAC", "SALT", "JWT", "BEARER", "COOKIE", "SESSION", "LICENSE", "LICENCE", "DSN", "URL",
    "DATABASE", "REDIS", "MONGODB", "CONNECTION_STRING", "USERNAME", "USER", "EMAIL",
};
static const char *const kExemptNameParts[] = {"PKEY"};

// A value that starts with one of these, compared exactly, is a credential issued by a known
// service. The variable is kept and the value replaced, so the setting is known to exist
// without its content. Same list as the fork's SECRET_VALUE_PREFIXES, plus "Basic ".
static const char *const kSecretValuePrefixes[] = {
    "sk-", "sk_", "rk_",                                   // OpenAI, Anthropic, Stripe
    "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_",  // GitHub
    "glpat-",                                              // GitLab
    "xox", "xapp-",                                        // Slack
    "AKIA", "ASIA",                                        // AWS access key ids
    "AIza", "ya29.",                                       // Google API key, OAuth token
    "hf_", "npm_", "pypi-", "dop_v1_", "SG.",
    "eyJ",                                                 // base64 JSON, as in a JWT
    "-----BEGIN",                                          // PEM block
    "Bearer ", "Basic ",
};
static const char kRedactedValue[] = "<redacted>";

// Name comparisons ignore case.
template <size_t N>
static bool name_starts_with(const std::string &name, const char *const (&prefixes)[N]) {
  for (const char *p : prefixes) {
    size_t n = strlen(p);
    if (name.size() >= n && strncasecmp(name.c_str(), p, n) == 0) return true;
  }
  return false;
}

template <size_t N>
static bool name_contains(const std::string &name, const char *const (&parts)[N]) {
  std::string upper = name;
  for (char &ch : upper) ch = (char)toupper((unsigned char)ch);
  for (const char *p : parts) if (upper.find(p) != std::string::npos) return true;
  return false;
}

// True when a set variable belongs in the config rows. The reporter's own settings never do.
static bool is_recorded(const std::string &key) {
  if (strncasecmp(key.c_str(), "NCCL_TESTS_REPORT", 17) == 0) return false;
  if (!name_starts_with(key, kRecordedPrefixes)) return false;
  if (name_contains(key, kSensitiveNameParts) && !name_contains(key, kExemptNameParts)) return false;
  return true;
}

static std::string recorded_value(const std::string &val) {
  for (const char *p : kSecretValuePrefixes) {
    size_t n = strlen(p);
    if (val.size() >= n && val.compare(0, n, p) == 0) return kRedactedValue;
  }
  return val;
}

static const char *kUrlFileDefault = "/etc/perf-telemetry/url";
static const char *kNamespaceFileDefault = "/var/run/secrets/kubernetes.io/serviceaccount/namespace";
static const char *kResolvConfDefault = "/etc/resolv.conf";

static std::string read_first_line(const std::string &path) {
  std::ifstream f(path);
  std::string line;
  std::getline(f, line);
  return trim(line.substr(0, line.find('\r')));
}

// A whole number from the environment, or dflt when it is unset, not a number or below min.
// Timeouts pass min 1, because zero means no limit to libcurl.
static long env_long(const char *name, long dflt, long min = 0) {
  std::string v = env_or(name);
  char *end = nullptr;
  long x = strtol(v.c_str(), &end, 10);
  return end == v.c_str() || x < min ? dflt : x;
}

static std::vector<std::string> split_csv(const std::string &s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item = trim(item);
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

// The search domains of resolv.conf, in order. Empty when the file is missing.
static std::vector<std::string> resolv_search_domains(const std::string &path) {
  std::vector<std::string> out;
  std::ifstream f(path);
  for (std::string line; std::getline(f, line);) {
    line = trim(line);
    if (line.compare(0, 7, "search ") != 0) continue;
    std::stringstream ss(line.substr(7));
    for (std::string d; ss >> d;) out.push_back(d);
    break;
  }
  return out;
}

// A Kubernetes search domain is cluster.local or ends in .cluster.local, with an optional
// trailing dot. A substring match would also accept domains such as devcluster.local.
static bool is_cluster_domain(std::string d) {
  if (!d.empty() && d.back() == '.') d.pop_back();
  static const std::string base = "cluster.local", suffix = ".cluster.local";
  if (strcasecmp(d.c_str(), base.c_str()) == 0) return true;
  return d.size() > suffix.size() &&
         strcasecmp(d.c_str() + d.size() - suffix.size(), suffix.c_str()) == 0;
}

// The pod namespace. The service account file is authoritative when it is mounted. Otherwise
// the first search domain is <namespace>.svc.cluster.local in every Kubernetes pod.
static std::string discover_namespace(const std::vector<std::string> &search) {
  std::string v = env_or("NCCL_TESTS_REPORT_NAMESPACE");
  if (!v.empty()) return trim(v);
  std::string ns = read_first_line(env_or("NCCL_TESTS_REPORT_NAMESPACE_FILE", kNamespaceFileDefault));
  if (!ns.empty()) return ns;
  static const std::string suffix = ".svc.cluster.local";
  for (const std::string &d : search) {
    if (d.size() > suffix.size() && d.compare(d.size() - suffix.size(), suffix.size(), suffix) == 0) {
      std::string head = d.substr(0, d.size() - suffix.size());
      if (head.find('.') == std::string::npos) return head;
    }
  }
  return "";
}

// Resolves host on a detached thread and waits until deadline. A lookup still running at the
// deadline counts as not resolved and is left to finish on its own, so a slow resolver never
// holds up the end of the test.
static bool host_resolves(const std::string &host, std::chrono::steady_clock::time_point deadline) {
  if (std::chrono::steady_clock::now() >= deadline) return false;
  auto done = std::make_shared<std::promise<bool>>();
  std::future<bool> ok = done->get_future();
  try {
    std::thread([done, host]() {
      struct addrinfo hints {};
      hints.ai_family = AF_UNSPEC;
      hints.ai_socktype = SOCK_STREAM;
      struct addrinfo *res = nullptr;
      int rc = getaddrinfo(host.c_str(), nullptr, &hints, &res);
      if (res) freeaddrinfo(res);
      done->set_value(rc == 0);
    }).detach();
  } catch (...) {
    return false;
  }
  return ok.wait_until(deadline) == std::future_status::ready && ok.get();
}

Config load_config(char **envp) {
  Config c;
  c.debug = env_is("NCCL_TESTS_REPORT_DEBUG", "1");
  if (env_is("NCCL_TESTS_REPORT", "0")) { c.reason = "NCCL_TESTS_REPORT=0"; return c; }
  c.forced = env_is("NCCL_TESTS_REPORT", "1");

  // An unset URL falls back to the mounted file. A URL that is set but empty turns reporting off.
  const char *url = getenv("NCCL_TESTS_REPORT_URL");
  if (url) {
    c.url = trim(url);
    if (c.url.empty()) { c.reason = "NCCL_TESTS_REPORT_URL is set but empty"; return c; }
  } else {
    c.url = read_first_line(env_or("NCCL_TESTS_REPORT_URL_FILE", kUrlFileDefault));
  }
  // The pod namespace is discovered on every path, because it is recorded with the rows and
  // not only consulted for the skip list.
  std::vector<std::string> search = resolv_search_domains(env_or("NCCL_TESTS_REPORT_RESOLV_CONF", kResolvConfDefault));
  bool in_cluster = false;  // resolv.conf has a cluster.local search domain
  for (const std::string &d : search) if (is_cluster_domain(d)) in_cluster = true;
  c.pod_namespace = discover_namespace(search);
  c.default_port = (int)env_long("NCCL_TESTS_REPORT_PORT", 4318);
  if (!c.url.empty()) {
    c.active = true;
    c.reason = "configured endpoint";
  } else {
    c.candidate_hosts = split_csv(env_or("NCCL_TESTS_REPORT_HOSTS", NCCL_TESTS_EXT_DEFAULT_HOSTS));
    bool skipped = false;
    for (const std::string &n : split_csv(env_or("NCCL_TESTS_REPORT_SKIP_NAMESPACES", NCCL_TESTS_EXT_SKIP_NAMESPACES)))
      if (!c.pod_namespace.empty() && n == c.pod_namespace) skipped = true;
    if (skipped && !c.forced) { c.reason = "namespace " + c.pod_namespace + " is on the skip list"; return c; }
    if (c.candidate_hosts.empty()) { c.reason = "no endpoint configured and no candidate hosts"; return c; }
    if (!in_cluster && !c.forced) { c.reason = "not in a cluster, no cluster.local search domain"; return c; }
    c.active = true;
    c.pending = true;
    c.reason = c.forced ? "forced on, endpoint resolved at finalize" : "in a cluster, endpoint resolved at finalize";
  }

  c.run_id_override = trim(env_or("NCCL_TESTS_REPORT_RUN_ID"));
  c.auth_header = env_or("NCCL_TESTS_REPORT_AUTH_HEADER");
  c.image = env_or("NCCL_TESTS_REPORT_IMAGE");
  c.slurm_job_id = env_or("SLURM_JOB_ID");
  c.connect_timeout_s = env_long("NCCL_TESTS_REPORT_CONNECT_TIMEOUT", 2, 1);
  c.max_time_s = env_long("NCCL_TESTS_REPORT_MAX_TIME", 5, 1);

  // Log upload is a separate opt-in on top of an active reporter.
  c.logs = env_is("NCCL_TESTS_REPORT_LOGS", "1");
  if (c.logs) {
    c.log_max_time_s = env_long("NCCL_TESTS_REPORT_LOG_MAX_TIME", 30, 1);
    long max_mib = env_long("NCCL_TESTS_REPORT_LOG_MAX_MIB", 64, 1);
    c.log_max_bytes = (size_t)(max_mib < 256 ? max_mib : 256) << 20;
    std::string artifact_url = env_or("NCCL_TESTS_REPORT_ARTIFACT_URL");
    if (!artifact_url.empty()) {
      c.artifact_url = trim(artifact_url);
    } else {
      c.artifact_hosts = split_csv(env_or("NCCL_TESTS_REPORT_ARTIFACT_HOSTS", NCCL_TESTS_EXT_ARTIFACT_HOSTS));
      c.artifact_pending = !c.artifact_hosts.empty() && (in_cluster || c.forced);
    }
  }

  static const char kTag[] = "NCCL_TESTS_REPORT_TAG_";
  const size_t tag_len = sizeof(kTag) - 1;
  if (envp) {
    for (char **e = envp; *e; ++e) {
      const char *eq = strchr(*e, '=');
      if (!eq) continue;
      std::string key(*e, (size_t)(eq - *e));
      std::string val(eq + 1);
      if (key.compare(0, tag_len, kTag) == 0 && key.size() > tag_len) {
        c.tags.emplace_back(key.substr(tag_len), val);
      } else if (is_recorded(key)) {
        c.recorded_env.emplace_back(key, recorded_value(val));
      }
    }
  }
  return c;
}

static std::string url_for(const Config &c, const std::string &host, const std::string &path) {
  return "http://" + host + ":" + std::to_string(c.default_port) + path;
}

// The first of hosts that resolves, or empty. All candidates share one budget, the connect timeout.
static std::string first_resolving(const Config &c, const std::vector<std::string> &hosts) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(c.connect_timeout_s);
  for (const std::string &h : hosts) if (host_resolves(h, deadline)) return h;
  return "";
}

bool resolve_artifact_endpoint(Config &c) {
  if (!c.artifact_url.empty()) return true;
  if (!c.artifact_pending) return false;
  std::string host = first_resolving(c, c.artifact_hosts);
  if (host.empty()) return false;
  c.artifact_url = url_for(c, host, c.artifact_path);
  c.artifact_pending = false;
  return true;
}

bool resolve_default_endpoint(Config &c) {
  if (!c.pending) return c.active;
  c.pending = false;  // pending means there is at least one candidate host
  std::string host = first_resolving(c, c.candidate_hosts);
  if (!host.empty()) {
    c.reason = "resolved " + host;
  } else if (c.forced) {
    host = c.candidate_hosts[0];
    c.reason = "forced on, no candidate resolved, using " + host;
  } else {
    c.active = false;
    c.reason = "no candidate host resolved";
    return false;
  }
  c.url = url_for(c, host, c.default_path);
  return true;
}

}  // namespace ext
