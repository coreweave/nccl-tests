#include "capture.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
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

// A child gets its extra descriptor as this number.
const int kChildFd = 3;

// posix_spawn hands a descriptor to the child with dup2, which clears close-on-exec on the
// copy. When the descriptor already has the target number there is no copy, and the flag may
// stay set. Moves such a descriptor to a higher number. Returns -1 when that fails.
int off_child_fd(int fd) {
  if (fd != kChildFd) return fd;
  int moved = fcntl(fd, F_DUPFD_CLOEXEC, kChildFd + 1);
  close(fd);
  return moved;
}

// A pipe with close-on-exec on both ends, neither of them kChildFd.
bool cloexec_pipe(int p[2]) {
  if (pipe(p) != 0) { p[0] = p[1] = -1; return false; }
  fcntl(p[0], F_SETFD, FD_CLOEXEC);
  fcntl(p[1], F_SETFD, FD_CLOEXEC);
  p[0] = off_child_fd(p[0]);
  p[1] = off_child_fd(p[1]);
  if (p[0] < 0 || p[1] < 0) { close_fd(p[0]); close_fd(p[1]); return false; }
  return true;
}

// Starts argv with read_end as its stdin, out_fd as its stdout and extra_fd as its fd 3.
// Its stderr is /dev/null: a helper's own messages, such as tee failing to append to a full
// file system, must not show up in the user's output. The failure is reported through the
// copy's status instead. block_xfsz starts it with SIGXFSZ blocked. Returns posix_spawnp's code.
int spawn_relay(char *const argv[], int read_end, int out_fd, int extra_fd, bool block_xfsz, pid_t *pid) {
  posix_spawn_file_actions_t fa;
  if (posix_spawn_file_actions_init(&fa) != 0) return ENOMEM;
  posix_spawn_file_actions_adddup2(&fa, read_end, 0);
  posix_spawn_file_actions_adddup2(&fa, out_fd, 1);
  posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_adddup2(&fa, extra_fd, kChildFd);
  posix_spawnattr_t at;
  posix_spawnattr_init(&at);
  sigset_t mask;
  sigemptyset(&mask);
  if (block_xfsz) sigaddset(&mask, SIGXFSZ);
  posix_spawnattr_setsigmask(&at, &mask);
  posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSIGMASK);
  int rc = posix_spawnp(pid, argv[0], &fa, &at, argv, environ);
  posix_spawn_file_actions_destroy(&fa);
  posix_spawnattr_destroy(&at);
  return rc;
}

// Starts `tee -a -i -- path` reading read_end and writing to out_fd. `--` ends option
// parsing, so a path that starts with '-' is still a file name.
// done_fd is the write end of a pipe that only this child keeps open, so its read end reports
// EOF once the child has exited.
bool spawn_tee(int read_end, int out_fd, int done_fd, const std::string &path, pid_t *pid, std::string *err) {
  // tee -i ignores SIGINT, so an interrupted test still has its output drained. Every other
  // signal keeps its default, so tee ends with the job, except SIGXFSZ, which is blocked.
  // Under a file size limit (ulimit -f) the copy can reach the limit. With the signal
  // delivered, tee would die, and the test's next write would find no reader and kill the
  // test with SIGPIPE. With it blocked, the append fails with EFBIG instead: tee keeps
  // passing output through and exits nonzero, so the copy counts as incomplete.
  char a0[] = "tee", a1[] = "-a", a2[] = "-i", a3[] = "--";
  std::string p = path;
  char *argv[] = {a0, a1, a2, a3, &p[0], nullptr};
  int rc = spawn_relay(argv, read_end, out_fd, done_fd, true, pid);
  if (rc != 0) { *err = std::string("cannot start tee: ") + strerror(rc); return false; }
  return true;
}

// Called when tee i is still holding earlier output after the wait in capture_stop. What the
// process writes from now on must not reach the destination ahead of that output, so it goes
// into a new pipe read by a relay that waits for the tee to exit (EOF on tee_done) and only
// then copies the pipe to the original descriptor. Like tee -i, the relay ignores SIGINT.
// The relay runs until the process closes its output, normally at exit. If it cannot be
// started, for example without sh on PATH, the direct descriptors stay in place.
void relay_after_tee(OutputCapture *c, int i) {
  if (c->tee_done[i] < 0 || c->saved[i] < 0) return;
  int p[2];
  if (!cloexec_pipe(p)) return;
  char a0[] = "sh", a1[] = "-c", a2[] = "trap '' INT; read -r x <&3; exec 3<&-; exec cat";
  char *argv[] = {a0, a1, a2, nullptr};
  pid_t pid;
  if (spawn_relay(argv, p[0], c->saved[i], c->tee_done[i], false, &pid) == 0) {
    dup2(p[1], i + 1);
    if (c->shared) dup2(p[1], 2);
  }
  close_fd(p[0]);
  close_fd(p[1]);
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
  // A random suffix, not only the PID: processes on different nodes can share dir and have
  // the same PID, and a crashed process leaves its file behind for a later one with its PID.
  // mkostemp creates the file with mode 0600 and fails rather than reuse a name.
  c->path = base + "/nccl-tests-output-" + std::to_string((int)getpid()) + "-XXXXXX";
  int f = mkostemp(&c->path[0], O_CLOEXEC);
  if (f < 0) { *err = "cannot create " + c->path + ": " + strerror(errno); c->path.clear(); return false; }
  close(f);
  fflush(stdout);
  fflush(stderr);
  keep_terminal_line_buffering();
  const bool shared = dest == Destination::kShared;
  c->shared = shared;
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
  // With a shared destination one tee writes to the original stdout, which is the same place
  // as stderr.
  for (int i = 0; i < npipes && ok; ++i) {
    // Only the tee keeps the write end of this pipe, so tee_done[i] reads EOF when it exits.
    int done[2];
    if (!cloexec_pipe(done)) { *err = "cannot create a pipe"; ok = false; break; }
    c->tee_done[i] = done[0];
    ok = spawn_tee(pipes[i][0], c->saved[i], done[1], c->path, &c->tee_pid[i], err);
    close_fd(done[1]);
  }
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
        // user should see. It finishes on its own; the copy is reported as incomplete. The
        // descriptors are direct again by now, so later output is put behind this tee.
        complete = false;
        relay_after_tee(c, i);
        break;
      }
      struct timespec ts = {0, 10 * 1000 * 1000};
      nanosleep(&ts, nullptr);
      waited += 10;
    }
    c->tee_pid[i] = -1;
  }
  for (int i = 0; i < 2; ++i) { close_fd(c->saved[i]); close_fd(c->tee_done[i]); }
  return complete;
}

}  // namespace ext
