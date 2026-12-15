// The row model of the columnar results API and its client-side limits.
// A row is {name, value, kind, version, context}. The API rejects the whole request on
// one bad row, so every rule is enforced here before anything is sent.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace ext {

struct Value {
  enum Kind { NONE, NUM, STR } kind = NONE;
  double num = 0;
  std::string str;
  static Value number(double d);
  static Value text(const std::string &s);
  bool empty() const { return kind == NONE; }
};

using Context = std::vector<std::pair<std::string, Value>>;

struct Row {
  std::string name;
  Value value;
  std::string kind;
  Context context;
};

// Limits of the API.
constexpr size_t kMaxKeyLen = 64;
constexpr size_t kMaxContextEntries = 64;
constexpr size_t kMaxKeysPerKind = 256;  // distinct context keys per kind in one request
constexpr size_t kMaxStringBytes = 32768;

// Add to a context, dropping empty strings and non-finite numbers.
void ctx_put(Context &c, const std::string &key, const std::string &s);
void ctx_put(Context &c, const std::string &key, double d);

// Append a row, unless the value is an empty string or not a finite number, or the name is
// longer than the API allows. Its context is base followed by extra with the API rules
// enforced. Keys become lowercase [a-z0-9_] starting with a letter, reserved names and repeated
// keys are dropped, at most 64 entries remain with tag_* dropped first, and strings are clipped.
void add_row(std::vector<Row> &rows, const char *kind, const std::string &name, const Value &v,
             const Context &base, const Context &extra);

// Compact JSON array of rows, which all carry the same version, clipped like any string. Once a
// kind has 256 distinct context keys, entries with a new key are left out of its later rows.
std::string rows_to_json(const std::vector<Row> &rows, const char *version);

}  // namespace ext
