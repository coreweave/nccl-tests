// Unit checks for the parts below the hooks: the helpers, the row rules and their JSON, and
// one HTTP PUT. Usage: foundation_test [url]. With a URL, the rows built here are sent to it.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "http.h"
#include "rows.h"
#include "util.h"

using namespace ext;

static int failures = 0;
#define CHECK(cond) \
  do { if (!(cond)) { ++failures; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

static void helpers() {
  CHECK(trim("  a b\n") == "a b");
  CHECK(clip_utf8("abc", 8) == "abc");
  CHECK(clip_utf8("a\xC3\xA9", 2) == "a");  // a code point is never split
  CHECK(humanize_size(8) == "8");
  CHECK(humanize_size(33554432ULL) == "32M");
  CHECK(humanize_size(3ULL << 29) == "1.5G");
  CHECK(dotted_nccl_version(22104) == "2.21.4");
  CHECK(dotted_nccl_version(0).empty());
  CHECK(cuda_major_minor(12040) == "12.4");
  CHECK(cuda_major_minor(0).empty());
  CHECK(basename_of("/opt/x/all_reduce_perf") == "all_reduce_perf");
  CHECK(basename_of("plain") == "plain");
  setenv("FOUNDATION_TEST_SET", "1", 1);
  setenv("FOUNDATION_TEST_EMPTY", "", 1);
  CHECK(env_or("FOUNDATION_TEST_SET", "d") == "1");
  CHECK(env_or("FOUNDATION_TEST_EMPTY", "d") == "d");
  CHECK(env_or("FOUNDATION_TEST_UNSET", "d") == "d");
  CHECK(env_is("FOUNDATION_TEST_SET", "1") && !env_is("FOUNDATION_TEST_UNSET", "1"));
  std::string a = uuid_v7(), b = uuid_v7();
  CHECK(a.size() == 36 && a[14] == '7' && a != b);
  timespec t{1, 500000000};
  CHECK(iso_utc_ms(t) == "1970-01-01T00:00:01.500Z");
  CHECK(seconds_between(t, timespec{3, 0}) == 1.5);
}

// Returns rows that follow the API rules, for the PUT.
static std::vector<Row> rows() {
  // A row needs a name and a value. An empty string and a non-finite number are not values.
  std::vector<Row> out;
  add_row(out, "k", "", Value::number(1), {}, {});
  add_row(out, "k", "n", Value::text(""), {}, {});
  add_row(out, "k", "n", Value::number(std::nan("")), {}, {});
  CHECK(out.empty());

  // A name longer than the API allows is not a row either. The limit counts bytes, so 16,384
  // two-byte characters fit and one more byte does not.
  std::string wide_name;
  for (size_t i = 0; i < kMaxStringBytes / 2; ++i) wide_name += "\xC3\xA9";
  std::vector<Row> named;
  add_row(named, "k", wide_name, Value::number(1), {}, {});
  add_row(named, "k", wide_name + "a", Value::number(1), {}, {});
  CHECK(named.size() == 1);

  // Context rules. Keys are lowercased and cut to 64 characters. A key that does not start
  // with a letter, or that the API reserves once it is normalized, is dropped. The first value
  // of a repeated key wins, base comes before extra, and tags come last.
  Context base, extra;
  ctx_put(base, "tag_keep", std::string("tag"));
  ctx_put(base, "Node", std::string("first"));
  ctx_put(base, "name", std::string("reserved"));
  ctx_put(base, "Ingested-At", std::string("reserved"));
  ctx_put(base, "1invalid", std::string("x"));
  ctx_put(base, "empty", std::string());
  ctx_put(base, "nonfinite", std::nan(""));
  ctx_put(extra, "node", std::string("second"));
  ctx_put(extra, "TAG_keep", std::string("later"));
  ctx_put(extra, "size-bytes", 8.0);
  ctx_put(extra, std::string(70, 'a'), std::string("long key"));
  add_row(out, "nccl-test-metric", "latency", Value::number(1.5), base, extra);
  CHECK(out.size() == 1);
  const Context c = out.empty() ? Context() : out[0].context;
  CHECK(c.size() == 4);
  if (c.size() == 4) {
    CHECK(c[0].first == "node" && c[0].second.str == "first");
    CHECK(c[1].first == "size_bytes" && c[1].second.num == 8);
    CHECK(c[2].first == std::string(kMaxKeyLen, 'a'));
    CHECK(c[3].first == "tag_keep" && c[3].second.str == "tag");
  }

  // At most 64 entries, and tags are the ones that give way.
  Context tags, fields;
  for (int i = 0; i < 70; ++i) ctx_put(tags, "tag_" + std::to_string(i), std::string("t"));
  for (int i = 0; i < 60; ++i) ctx_put(fields, "field_" + std::to_string(i), (double)i);
  add_row(out, "nccl-test-metric", "bandwidth", Value::number(2), tags, fields);
  CHECK(out.size() == 2);
  if (out.size() != 2) return out;  // the checks below read out.back()
  CHECK(out.back().context.size() == kMaxContextEntries);
  if (out.back().context.size() == kMaxContextEntries)
    CHECK(out.back().context[59].first == "field_59" && out.back().context[60].first == "tag_0");

  // JSON. A whole number prints without a fraction, strings are escaped, every row carries
  // the version, and a string longer than the API allows is cut.
  std::vector<Row> one;
  Context ctx;
  ctx_put(ctx, "unit", std::string("GB/s"));
  ctx_put(ctx, "note", std::string("a\"b\n"));
  add_row(one, "nccl-test-metric", "bandwidth", Value::number(42), {}, ctx);
  add_row(one, "nccl-test-config", "argv", Value::text("x"), {}, {});
  CHECK(rows_to_json(one, "1.0.0") ==
        "[{\"name\":\"bandwidth\",\"value\":42,\"kind\":\"nccl-test-metric\",\"version\":\"1.0.0\","
        "\"context\":{\"unit\":\"GB/s\",\"note\":\"a\\\"b\\n\"}},"
        "{\"name\":\"argv\",\"value\":\"x\",\"kind\":\"nccl-test-config\",\"version\":\"1.0.0\",\"context\":{}}]");
  CHECK(Value::text(std::string(kMaxStringBytes + 10, 'x')).str.size() == kMaxStringBytes);
  CHECK(rows_to_json({one[1]}, std::string(kMaxStringBytes + 1, 'v').c_str())
            .find("\"version\":\"" + std::string(kMaxStringBytes, 'v') + "\",") != std::string::npos);

  // A request carries at most 256 distinct context keys per kind. Five rows with 52 new keys
  // each would make 260, so the last four are left out. A key already sent stays, and
  // another kind has its own count.
  std::vector<Row> many;
  for (int r = 0; r < 5; ++r) {
    Context keys;
    for (int i = 0; i < 52; ++i) ctx_put(keys, "key_" + std::to_string(r * 52 + i), 1.0);
    add_row(many, "nccl-test-metric", "wide", Value::number(r), {}, keys);
  }
  Context again;
  ctx_put(again, "key_0", 2.0);
  ctx_put(again, "other", 2.0);
  add_row(many, "nccl-test-metric", "repeat", Value::number(1), {}, again);
  add_row(many, "nccl-test-config", "repeat", Value::text("x"), {}, again);
  const std::string wide = rows_to_json(many, "1.0.0");
  CHECK(wide.find("\"key_255\":") != std::string::npos && wide.find("\"key_256\":") == std::string::npos);
  CHECK(wide.find("\"context\":{\"key_0\":2}}") != std::string::npos);
  CHECK(wide.find("\"context\":{\"key_0\":2,\"other\":2}}") != std::string::npos);

  // Bytes that are not UTF-8 would make the API reject the whole request, so each becomes '?'.
  // Here: one stray byte, three valid sequences, an overlong form, a surrogate and a cut-off one.
  add_row(out, "nccl-test-config", "argv",
          Value::text("a\xFFz \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \xC0\xAF \xED\xA0\x80 \xE2\x82"), {}, {});
  CHECK(out.size() == 3);
  if (out.size() != 3) return out;
  CHECK(rows_to_json({out.back()}, "1.0.0") ==
        "[{\"name\":\"argv\",\"value\":\"a?z \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 ?? ??? ??\","
        "\"kind\":\"nccl-test-config\",\"version\":\"1.0.0\",\"context\":{}}]");
  out.insert(out.end(), many.begin(), many.end());  // sent too, so the mock sees the per-kind count
  return out;
}

static void http(const char *url, const std::vector<Row> &sent) {
  HttpOptions o;
  o.connect_timeout_s = 1;
  o.max_time_s = 2;
  std::string err;
  // Nothing listens on port 9, so this fails, with a reason and without hanging.
  CHECK(!http_put("http://127.0.0.1:9/x", "[]", "application/json", o, &err) && !err.empty());
  if (url == nullptr) return;
  err.clear();
  CHECK(http_put(url, rows_to_json(sent, "1.0.0"), "application/json", o, &err));
  if (!err.empty()) fprintf(stderr, "PUT failed: %s\n", err.c_str());
}

int main(int argc, char **argv) {
  helpers();
  http(argc > 1 ? argv[1] : nullptr, rows());
  if (failures) fprintf(stderr, "%d check(s) failed\n", failures);
  return failures ? 1 : 0;
}
