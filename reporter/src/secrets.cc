#include "secrets.h"

#include <ctype.h>
#include <string.h>
#include <strings.h>

namespace ext {

const char kRedacted[] = "<redacted>";

namespace {

// A name containing one of these parts holds a credential or an identity, unless it also
// contains an exempt part. InfiniBand partition keys are settings, not secrets. The parts and
// the value prefixes below mirror the fork's SENSITIVE_ENV_NAME_PARTS and SECRET_VALUE_PREFIXES
// (src/util.cu); keep them in sync, adding to both.
const char *const kSensitiveNameParts[] = {
    "KEY", "TOKEN", "SECRET", "PASS", "PWD", "CRED", "AUTH", "PRIVATE", "SIGNING", "SIGNATURE",
    "HMAC", "SALT", "JWT", "BEARER", "COOKIE", "SESSION", "LICENSE", "LICENCE", "DSN", "URL",
    "DATABASE", "REDIS", "MONGODB", "CONNECTION_STRING", "USERNAME", "USER", "EMAIL",
};
const char *const kExemptNameParts[] = {"PKEY"};

// A value that starts with one of these, compared exactly, is a credential issued by a known
// service. Same list as the fork's SECRET_VALUE_PREFIXES, plus "Basic ".
const char *const kSecretValuePrefixes[] = {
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

// Inside a log a token has no clear end, so each prefix needs enough token characters after it
// to rule out ordinary words. AWS key ids are exactly 16 upper-case letters or digits after the
// prefix; the rest need at least min_rest.
struct TokenPrefix {
  const char *prefix;
  size_t min_rest;
  bool aws_key_id;
};
const TokenPrefix kTokenPrefixes[] = {
    {"github_pat_", 20, false}, {"ghp_", 20, false}, {"gho_", 20, false}, {"ghu_", 20, false},
    {"ghs_", 20, false},        {"ghr_", 20, false}, {"glpat-", 16, false}, {"xoxb-", 10, false},
    {"xoxp-", 10, false},       {"xoxa-", 10, false}, {"xoxs-", 10, false}, {"sk_live_", 16, false},
    {"sk_test_", 16, false},    {"sk-", 20, false},  {"AIza", 30, false}, {"ya29.", 20, false},
    {"AKIA", 16, true},         {"ASIA", 16, true},  {"eyJ", 20, false},
};

bool is_word(char c) { return isalnum((unsigned char)c) || c == '_'; }
bool is_name_char(char c) { return is_word(c) || c == '-'; }
bool is_token_char(char c) {
  return isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.' || c == '+' || c == '/' || c == '=';
}
bool is_space(char c) { return c == ' ' || c == '\t'; }

bool starts_with_ci(const std::string &s, size_t i, const char *p) {
  size_t n = strlen(p);
  return s.size() - i >= n && strncasecmp(s.c_str() + i, p, n) == 0;
}

size_t line_end(const std::string &s, size_t i) {
  size_t e = s.find('\n', i);
  return e == std::string::npos ? s.size() : e;
}

// The length of a known-service token at i, or 0.
size_t token_at(const std::string &s, size_t i) {
  for (const TokenPrefix &t : kTokenPrefixes) {
    size_t n = strlen(t.prefix);
    if (s.compare(i, n, t.prefix) != 0) continue;
    size_t j = i + n;
    if (t.aws_key_id) {
      size_t k = j;
      while (k < s.size() && k - j < 16 && (isupper((unsigned char)s[k]) || isdigit((unsigned char)s[k]))) ++k;
      if (k - j == 16 && (k == s.size() || !is_word(s[k]))) return k - i;
      continue;
    }
    while (j < s.size() && is_token_char(s[j])) ++j;
    if (j - i - n < t.min_rest) continue;
    // A JWT is three base64url parts separated by dots.
    if (t.prefix[0] == 'e' && !memchr(s.data() + i, '.', j - i)) continue;
    return j - i;
  }
  return 0;
}

// The length of a run of token characters at i.
size_t token_run(const std::string &s, size_t i) {
  size_t j = i;
  while (j < s.size() && is_token_char(s[j])) ++j;
  return j - i;
}

// The end of the PEM block whose BEGIN marker is at i, or npos when nothing there is to be
// removed. A private key block is always removed: through its END marker, or to the end of
// the log when it has none. With any_block, as for the value of a sensitive assignment, any
// other block that has an END marker is removed too. The END marker may sit on the BEGIN
// line, as in a key printed with escaped newlines.
size_t pem_block_end(const std::string &s, size_t i, bool any_block) {
  if (s.compare(i, 11, "-----BEGIN ") != 0) return std::string::npos;
  size_t eol = line_end(s, i);
  bool priv = s.substr(i, eol - i).find("PRIVATE KEY-----") != std::string::npos;
  if (!priv && !any_block) return std::string::npos;
  size_t end = s.find("-----END ", i + 11);
  if (end == std::string::npos) return priv ? s.size() : std::string::npos;
  size_t end_eol = line_end(s, end);
  size_t close = s.find("-----", end + 9);
  return (close == std::string::npos || close >= end_eol) ? end_eol : close + 5;
}

// The index just past the next `quote`, searching from i, or npos when there is none. A quoted
// value may run over several lines, so the search does not stop at a line end. A backslash
// escapes the character after it, so \" does not end a quoted value.
size_t after_closing_quote(const std::string &s, size_t i, char quote) {
  const size_t n = s.size();
  while (i < n && s[i] != quote) i += (s[i] == '\\' && i + 1 < n) ? 2 : 1;
  return i < n ? i + 1 : std::string::npos;
}

// True when the name at i opens its line, alone or after `export `, as in the output of env
// or a sourced file. The value of such a line runs to the line end, spaces included.
bool opens_line(const std::string &s, size_t i) {
  if (i >= 7 && s.compare(i - 7, 7, "export ") == 0) i -= 7;
  return i == 0 || s[i - 1] == '\n';
}

}  // namespace

bool is_sensitive_name(const std::string &name) {
  std::string upper = name;
  for (char &ch : upper) ch = (char)toupper((unsigned char)ch);
  bool sensitive = false;
  for (const char *p : kSensitiveNameParts) if (upper.find(p) != std::string::npos) { sensitive = true; break; }
  if (!sensitive) return false;
  for (const char *p : kExemptNameParts) if (upper.find(p) != std::string::npos) return false;
  return true;
}

bool has_secret_value_prefix(const std::string &value) {
  for (const char *p : kSecretValuePrefixes) {
    size_t n = strlen(p);
    if (value.size() >= n && value.compare(0, n, p) == 0) return true;
  }
  return false;
}

std::string scrub_log(const std::string &in, size_t *redactions) {
  std::string out;
  out.reserve(in.size());
  size_t count = 0;
  size_t i = 0;
  const size_t n = in.size();
  while (i < n) {
    char c = in[i];
    bool boundary = i == 0 || !is_name_char(in[i - 1]);

    // A PEM private key block, through its END line. Without an END line, the rest of the log.
    if (c == '-') {
      size_t stop = pem_block_end(in, i, false);
      if (stop != std::string::npos) {
        out += "<redacted private key>";
        ++count;
        i = stop;
        continue;
      }
    }

    // An Authorization header: everything after the colon on that line.
    if (boundary && (c == 'A' || c == 'a') && starts_with_ci(in, i, "authorization:")) {
      size_t j = i + 14;
      out.append(in, i, j - i);
      while (j < n && is_space(in[j])) out.push_back(in[j++]);
      size_t eol = line_end(in, j);
      if (eol > j) { out += kRedacted; ++count; }
      i = eol;
      continue;
    }

    // A Bearer token anywhere.
    if (boundary && (c == 'B' || c == 'b') && starts_with_ci(in, i, "bearer ")) {
      size_t j = i + 7;
      while (j < n && is_space(in[j])) ++j;
      size_t len = token_run(in, j);
      if (len >= 8) {
        out.append(in, i, j - i);
        out += kRedacted;
        ++count;
        i = j + len;
        continue;
      }
    }

    // A token that starts like a known service's.
    if (boundary) {
      size_t len = token_at(in, i);
      if (len) {
        out += kRedacted;
        ++count;
        i += len;
        continue;
      }
    }

    // The password in scheme://user:password@host.
    if (c == ':' && in.compare(i, 3, "://") == 0) {
      size_t j = i + 3, colon = std::string::npos;
      while (j < n && in[j] != '@' && in[j] != '/' && !isspace((unsigned char)in[j])) {
        if (in[j] == ':' && colon == std::string::npos) colon = j;
        ++j;
      }
      if (j < n && in[j] == '@' && colon != std::string::npos && j > colon + 1) {
        out.append(in, i, colon + 1 - i);
        out += kRedacted;
        ++count;
        i = j;
        continue;
      }
    }

    // NAME=value with a sensitive name, as in an environment dump or a --password=... flag.
    // A whole word is copied at once, so token checks never start inside one.
    if ((isalpha((unsigned char)c) || c == '_') && (i == 0 || !is_word(in[i - 1]))) {
      size_t j = i;
      while (j < n && is_name_char(in[j])) ++j;
      std::string name = in.substr(i, j - i);
      if (j < n && in[j] == '=' && is_sensitive_name(name)) {
        out.append(in, i, j + 1 - i);
        size_t k = j + 1;
        const bool quoted = k < n && (in[k] == '"' || in[k] == '\'');
        const size_t v = quoted ? k + 1 : k;  // where the value itself starts
        size_t stop;
        // The value is taken whole before any other rule looks at it, so a value with a
        // structure of its own must be measured here: a PEM block or a quoted value can run
        // over several lines, a line of its own as in env output runs to the line end, and
        // "Bearer token" or "Basic token" has a space inside it. A quote that is never
        // closed ends the value at the line end, so one stray quote cannot blank the log.
        size_t pem = v < n ? pem_block_end(in, v, true) : std::string::npos;
        if (pem != std::string::npos) {
          stop = pem;
          if (quoted) {
            size_t q = after_closing_quote(in, stop, in[k]);
            if (q != std::string::npos && q <= line_end(in, stop) + 1) stop = q;
          }
        } else if (quoted) {
          size_t q = after_closing_quote(in, v, in[k]);
          stop = q == std::string::npos ? line_end(in, v) : q;
        } else if (opens_line(in, i)) {
          stop = line_end(in, k);
        } else {
          stop = k;
          const size_t scheme = starts_with_ci(in, k, "bearer ") ? 7 : starts_with_ci(in, k, "basic ") ? 6 : 0;
          if (scheme) {
            stop = k + scheme;
            while (stop < n && is_space(in[stop])) ++stop;
          }
          while (stop < n && !isspace((unsigned char)in[stop])) ++stop;
        }
        if (stop > k) { out += kRedacted; ++count; }
        i = stop;
        continue;
      }
      out += name;
      i = j;
      continue;
    }

    out.push_back(c);
    ++i;
  }
  if (redactions) *redactions = count;
  return out;
}

}  // namespace ext
