#include "capture.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <stdio_ext.h>
#endif

extern char **environ;

namespace ext {

namespace {

void close_fd(int &fd) {
  if (fd >= 0) close(fd);
  fd = -1;
}

// Starts `tee -a -i -- path` reading read_end and writing to out_fd. Its own errors go to
// err_fd. `--` ends option parsing, so a path that starts with '-' is still a file name.
bool spawn_tee(int read_end, int out_fd, int err_fd, const std::string &path, pid_t *pid, std::string *err) {
  posix_spawn_file_actions_t fa;
  if (posix_spawn_file_actions_init(&fa) != 0) { *err = "posix_spawn_file_actions_init failed"; return false; }
  posix_spawn_file_actions_adddup2(&fa, read_end, 0);
  posix_spawn_file_actions_adddup2(&fa, out_fd, 1);
  posix_spawn_file_actions_adddup2(&fa, err_fd, 2);
  posix_spawnattr_t at;
  posix_spawnattr_init(&at);
  // tee -i ignores SIGINT, so an interrupted test still has its output drained. Every other
  // signal keeps its default, so tee ends with the job.
  sigset_t none;
  sigemptyset(&none);
  posix_spawnattr_setsigmask(&at, &none);
  posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSIGMASK);
  char a0[] = "tee", a1[] = "-a", a2[] = "-i", a3[] = "--";
  std::string p = path;
  char *argv[] = {a0, a1, a2, a3, &p[0], nullptr};
  int rc = posix_spawnp(pid, "tee", &fa, &at, argv, environ);
  posix_spawn_file_actions_destroy(&fa);
  posix_spawnattr_destroy(&at);
  if (rc != 0) { *err = std::string("cannot start tee: ") + strerror(rc); return false; }
  return true;
}

enum class Destination { kSeparate, kShared, kAmbiguous };

// True when fd 1 and fd 2 share one open file description, so one offset. File status flags
// belong to the description, not the descriptor: a flag set through fd 1 shows on fd 2 only
// when they share it. O_NONBLOCK does nothing on a regular file, so toggling it for the check
// cannot change a write, and it is put back right away. kcmp(2) would answer directly, but
// seccomp often blocks it in containers. *known is false when a fcntl call failed.
bool shares_description(bool *known) {
  *known = false;
  int f1 = fcntl(1, F_GETFL), f2 = fcntl(2, F_GETFL);
  if (f1 < 0 || f2 < 0) return false;
  *known = true;
  if ((f1 ^ f2) & O_NONBLOCK) return false;  // differ already: two descriptions
  if (fcntl(1, F_SETFL, f1 ^ O_NONBLOCK) < 0) { *known = false; return false; }
  int after = fcntl(2, F_GETFL);
  fcntl(1, F_SETFL, f1);
  if (after < 0) { *known = false; return false; }
  return ((after ^ f2) & O_NONBLOCK) != 0;
}

// Where fd 1 and fd 2 lead. kShared: the same terminal, pipe, socket, or one open of a file
// (`>log 2>&1`); one pipe and one tee then keep their order exactly. kSeparate: different
// places, one pipe and tee each. kAmbiguous: two separate opens of the same regular file
// (`>log 2>log`). Each has its own offset, so the program's writes overwrite each other in a
// way a copy through tee cannot reproduce, and merging them would change the file. No copy
// is kept then.
Destination destination() {
  struct stat a, b;
  if (fstat(1, &a) != 0 || fstat(2, &b) != 0) return Destination::kSeparate;
  if (S_ISCHR(a.st_mode) && S_ISCHR(b.st_mode))
    return a.st_rdev == b.st_rdev ? Destination::kShared : Destination::kSeparate;
  if (a.st_dev != b.st_dev || a.st_ino != b.st_ino) return Destination::kSeparate;
  if (!S_ISREG(a.st_mode)) return Destination::kShared;  // a pipe or socket has no offset
  bool known = false;
  bool shared = shares_description(&known);
  if (!known) return Destination::kAmbiguous;
  return shared ? Destination::kShared : Destination::kAmbiguous;
}

// stdio picks stdout's buffering on its first use: line buffering for a terminal, full
// buffering otherwise. Once fd 1 is a pipe, a first use would pick full buffering. When stdout
// is a terminal and has no buffer yet, fix line buffering now. A buffer that exists keeps its
// mode, including one the program set itself.
void keep_terminal_line_buffering() {
  if (!isatty(1)) return;
#ifdef __GLIBC__
  if (__fbufsize(stdout) != 0) return;
#endif
  setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
}

}  // namespace

bool capture_start(OutputCapture *c, const std::string &dir, std::string *err) {
  if (c->active) return true;
  std::string base = dir.empty() ? "/tmp" : dir;
  const Destination dest = destination();
  if (dest == Destination::kAmbiguous) {
    *err = "stdout and stderr are two separate opens of the same file, and a copy would change what lands in it";
    return false;
  }
  c->path = base + "/nccl-tests-output-" + std::to_string((int)getpid()) + ".log";
  int f = open(c->path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (f < 0) { *err = "cannot create " + c->path + ": " + strerror(errno); c->path.clear(); return false; }
  close(f);
  fflush(stdout);
  fflush(stderr);
  keep_terminal_line_buffering();
  const bool shared = dest == Destination::kShared;
  const int npipes = shared ? 1 : 2;
  int pipes[2][2] = {{-1, -1}, {-1, -1}};
  bool ok = true;
  for (int i = 0; i < 2 && ok; ++i) {
    c->saved[i] = fcntl(i + 1, F_DUPFD_CLOEXEC, 3);
    if (c->saved[i] < 0) { *err = "cannot duplicate fd " + std::to_string(i + 1); ok = false; }
  }
  for (int i = 0; i < npipes && ok; ++i) {
    if (pipe(pipes[i]) != 0) { *err = "cannot create a pipe"; ok = false; break; }
    fcntl(pipes[i][0], F_SETFD, FD_CLOEXEC);
    fcntl(pipes[i][1], F_SETFD, FD_CLOEXEC);
  }
  // tee's own error messages go to the original stderr. With a shared destination one tee
  // writes to the original stdout, which is the same place as stderr.
  for (int i = 0; i < npipes && ok; ++i)
    ok = spawn_tee(pipes[i][0], c->saved[i], c->saved[1], c->path, &c->tee_pid[i], err);
  if (ok) {
    for (int fd = 1; fd <= 2 && ok; ++fd) {
      int w = pipes[shared ? 0 : fd - 1][1];
      if (dup2(w, fd) < 0) { *err = "cannot redirect fd " + std::to_string(fd); ok = false; }
    }
  }
  for (int i = 0; i < 2; ++i) { close_fd(pipes[i][0]); close_fd(pipes[i][1]); }
  if (!ok) {
    // Put back whatever was replaced, then let any started tee see EOF and exit.
    for (int i = 0; i < 2; ++i) if (c->saved[i] >= 0) dup2(c->saved[i], i + 1);
    c->active = true;  // so capture_stop reaps the children and closes the saved fds
    capture_stop(c, 1000);
    unlink(c->path.c_str());
    c->path.clear();
    return false;
  }
  c->active = true;
  return true;
}

bool capture_stop(OutputCapture *c, int wait_ms) {
  if (!c->active) return true;
  c->active = false;
  fflush(stdout);
  fflush(stderr);
  // Pointing fd 1 and fd 2 back at the originals closes the last write end of each pipe, so
  // each tee reads EOF once it has passed everything through.
  for (int i = 0; i < 2; ++i) {
    if (c->saved[i] >= 0) dup2(c->saved[i], i + 1);
  }
  bool complete = true;
  for (int i = 0; i < 2; ++i) {
    if (c->tee_pid[i] <= 0) continue;
    int waited = 0;
    for (;;) {
      int st;
      pid_t r = waitpid(c->tee_pid[i], &st, WNOHANG);
      if (r == c->tee_pid[i]) {
        // tee exits nonzero when it could not append everything, for example on a full
        // temporary file system, while it still passed the output through. Only a clean exit
        // means the copy is whole.
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) complete = false;
        break;
      }
      if (r < 0 && errno != EINTR) {
        // The exit status is lost, for example ECHILD when the program ignores SIGCHLD and the
        // child was reaped automatically. A copy that cannot be confirmed is not sent as whole.
        complete = false;
        break;
      }
      if (waited >= wait_ms) {
        // Still passing output to a slow consumer. Never kill it: that would drop output the
        // user should see. It finishes on its own; the copy is reported as incomplete.
        complete = false;
        break;
      }
      struct timespec ts = {0, 10 * 1000 * 1000};
      nanosleep(&ts, nullptr);
      waited += 10;
    }
    c->tee_pid[i] = -1;
  }
  for (int i = 0; i < 2; ++i) close_fd(c->saved[i]);
  return complete;
}

}  // namespace ext
