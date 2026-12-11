#include "logs.h"

#include <sys/stat.h>

#include <algorithm>
#include <fstream>

#include "util.h"

namespace ext {

std::string nccl_debug_file_path(const char *pattern, const std::string &host, int pid) {
  if (pattern == nullptr || *pattern == '\0') return "";
  std::string out;
  for (const char *p = pattern; *p; ++p) {
    if (*p != '%') { out.push_back(*p); continue; }
    char next = p[1];
    if (next == '\0') { out.push_back('%'); break; }
    ++p;
    if (next == '%') out.push_back('%');
    else if (next == 'h') out += short_host(host);  // NCCL uses the name up to the first dot
    else if (next == 'p') out += std::to_string(pid);
    else { out.push_back('%'); out.push_back(next); }
  }
  return out;
}

std::string artifact_name_part(const std::string &s) {
  std::string out;
  for (char c : s) {
    bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
    out.push_back(safe ? c : '_');
  }
  return out.empty() ? "unknown" : out;
}

bool read_file_capped(const std::string &path, size_t max_bytes, std::string *body, size_t *size) {
  struct stat st;
  if (path.empty() || stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  if (size) *size = (size_t)st.st_size;
  if ((size_t)st.st_size > max_bytes) return false;
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  // Read in bounded chunks so memory scales with the log's actual size, not the limit. Stop one
  // byte past the limit at most, so a file that grew after stat is caught without buffering
  // what it grew by.
  body->clear();
  char chunk[64 * 1024];
  while (body->size() <= max_bytes) {
    size_t want = std::min(sizeof(chunk), max_bytes + 1 - body->size());
    f.read(chunk, (std::streamsize)want);
    std::streamsize got = f.gcount();
    if (got <= 0) break;
    body->append(chunk, (size_t)got);
  }
  // A read error ends the loop like end of file does, so check for it: an incomplete log is
  // unreadable, not delivered. A file that grew past the limit after stat reports its new size.
  bool grew = !f.bad() && body->size() > max_bytes;
  if (grew && size) *size = body->size();
  if (f.bad() || grew) {
    body->clear();
    body->shrink_to_fit();
    return false;
  }
  return true;
}

}  // namespace ext
