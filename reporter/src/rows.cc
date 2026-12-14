#include "rows.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "util.h"

namespace ext {

Value Value::number(double d) {
  Value v;
  if (std::isfinite(d)) { v.kind = NUM; v.num = d; }
  return v;
}

Value Value::text(const std::string &s) {
  Value v;
  if (!s.empty()) { v.kind = STR; v.str = clip_utf8(s, kMaxStringBytes); }
  return v;
}

static void put(Context &c, const std::string &key, Value v) {
  if (!v.empty()) c.emplace_back(key, std::move(v));
}
void ctx_put(Context &c, const std::string &key, const std::string &s) { put(c, key, Value::text(s)); }
void ctx_put(Context &c, const std::string &key, double d) { put(c, key, Value::number(d)); }

static std::string sanitize_key(const std::string &in) {
  std::string k;
  k.reserve(std::min(in.size(), kMaxKeyLen));
  for (unsigned char ch : in) {
    if (k.size() == kMaxKeyLen) break;
    if (ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch - 'A' + 'a');
    if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_') k.push_back((char)ch);
    else k.push_back('_');
  }
  return k;
}

// A key must start with a letter and must not be a name the API reserves.
static bool key_ok(const std::string &k) {
  static const char *kReserved[] = {"name", "value", "value_string", "kind", "version",
                                    "run_id", "region", "zone", "cluster", "cluster_org"};
  if (k.empty() || !(k[0] >= 'a' && k[0] <= 'z')) return false;
  for (const char *r : kReserved) if (k == r) return false;
  return true;
}

static Context clean_context(const Context &base, const Context &extra) {
  // Non-tag entries first, so tag_* are the ones dropped when the row is too wide.
  Context out;
  out.reserve(std::min(base.size() + extra.size(), kMaxContextEntries));
  for (bool tags : {false, true}) {
    for (const Context *input : {&base, &extra}) {
      for (const auto &kv : *input) {
        if (out.size() >= kMaxContextEntries) return out;
        if ((kv.first.compare(0, 4, "tag_") == 0) != tags) continue;
        std::string k = sanitize_key(kv.first);
        if (!key_ok(k) || kv.second.empty()) continue;
        bool dup = false;
        for (const auto &o : out) if (o.first == k) { dup = true; break; }
        if (!dup) out.emplace_back(std::move(k), kv.second);
      }
    }
  }
  return out;
}

void add_row(std::vector<Row> &rows, const char *kind, const std::string &name, const Value &v,
             const Context &base, const Context &extra) {
  if (!name.empty() && !v.empty()) rows.push_back({name, v, kind, clean_context(base, extra)});
}

static void json_str(std::string &o, const std::string &s) {
  o.push_back('"');
  for (unsigned char ch : s) {
    switch (ch) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (ch < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", ch); o += b; }
        else o.push_back((char)ch);
    }
  }
  o.push_back('"');
}

static void json_value(std::string &o, const Value &v) {
  if (v.kind == Value::STR) { json_str(o, v.str); return; }
  char b[40];
  if (std::floor(v.num) == v.num && std::fabs(v.num) < 1e15) snprintf(b, sizeof(b), "%.0f", v.num);
  else snprintf(b, sizeof(b), "%.17g", v.num);
  o += b;
}

std::string rows_to_json(const std::vector<Row> &rows, const char *version) {
  std::string tail = ",\"version\":";
  json_str(tail, version);
  tail += ",\"context\":{";
  std::string o;
  o.reserve(rows.size() * 400);
  o.push_back('[');
  for (const Row &r : rows) {
    if (o.size() > 1) o.push_back(',');
    o += "{\"name\":"; json_str(o, r.name);
    o += ",\"value\":"; json_value(o, r.value);
    o += ",\"kind\":"; json_str(o, r.kind);
    o += tail;
    bool first = true;
    for (const auto &kv : r.context) {
      if (!first) o.push_back(',');
      first = false;
      json_str(o, kv.first); o.push_back(':'); json_value(o, kv.second);
    }
    o += "}}";
  }
  o.push_back(']');
  return o;
}

}  // namespace ext
