// hygiene.cpp -- what the loader checks about a plugin's path before dlopen.
//
// Loading hygiene, not security (D39 line 44; plugin-seams §3.13 options A+B;
// Hillel's decision 2026-11-24). The checks refuse a path that a typo, a relative
// search, or a directory other users can write could change. They prove nothing
// about what the library does: there is no hash and no signature here.
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

#include <climits>
#include <cstdio>
#include <cstdlib>

#include "csrc/plugin_host/host_internal.h"

namespace tnd::plugin_host {
namespace {

// "" when `p` is owned by root or by `server_uid` and nobody else can write it;
// otherwise the reason.
std::string owner_and_mode(const std::string &p, bool is_dir, uid_t server_uid) {
  struct stat st {};
  if (::stat(p.c_str(), &st) != 0) return "cannot stat " + p;
  if (is_dir ? !S_ISDIR(st.st_mode) : !S_ISREG(st.st_mode))
    return p + (is_dir ? " is not a directory" : " is not a regular file");
  if (st.st_uid != 0 && st.st_uid != server_uid) {
    return p + " is owned by uid " + std::to_string(st.st_uid) +
           "; loading rule: owner root or the server's user";
  }
  if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
    char mode[8];
    std::snprintf(mode, sizeof mode, "%04o", unsigned(st.st_mode & 07777));
    return p + std::string(" is ") + ((st.st_mode & S_IWOTH) ? "world" : "group") +
           "-writable (mode " + mode + "); loading rule: no group or world write";
  }
  return "";
}

}  // namespace

std::string real_path_check(const std::string &path, std::string *resolved) {
  return real_path_check_for_uid(path, ::geteuid(), resolved);
}

std::string real_path_check_for_uid(const std::string &path, uint32_t server_uid,
                                    std::string *resolved) {
  // Check the file the caller will open, not the name: resolve every symlink, then
  // check the real file and each real parent. The caller opens the resolved path,
  // so a link swapped after this check is not followed.
  char buf[PATH_MAX];
  if (::realpath(path.c_str(), buf) == nullptr) return "cannot resolve " + path;
  const std::string real = buf;
  std::string why = owner_and_mode(real, /*is_dir=*/false, server_uid);
  if (!why.empty()) return why;
  std::string dir = real;
  while (true) {
    const size_t slash = dir.find_last_of('/');
    dir = slash == 0 ? "/" : dir.substr(0, slash);
    why = owner_and_mode(dir, /*is_dir=*/true, server_uid);
    if (!why.empty()) return why;
    if (dir == "/") break;
  }
  if (resolved) *resolved = real;
  return "";
}

// True when the process runs set-uid, set-gid or with raised capabilities.
// Linux reads the kernel's AT_SECURE flag; macOS and the BSDs have issetugid(),
// which reports the same set-id start. Other systems fail closed.
static bool raised_privileges() {
#if defined(__linux__)
  return ::getauxval(AT_SECURE) != 0;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
  return ::issetugid() != 0;
#else
  return true;
#endif
}

std::string hygiene_check(const std::string &path, std::string *resolved) {
  if (path.empty() || path[0] != '/') return "the path is not absolute: \"" + path + "\"";
  if (raised_privileges()) return "the process runs set-uid or with raised capabilities";
  return real_path_check(path, resolved);
}

std::string model_root_check(const std::string &root, std::string *canonical) {
  char buf[PATH_MAX];
  if (::realpath(root.c_str(), buf) == nullptr) return "the root " + root + " does not exist";
  struct stat st {};
  if (::stat(buf, &st) != 0) return "cannot stat the root " + std::string(buf);
  if (!S_ISDIR(st.st_mode)) return "the root " + std::string(buf) + " is not a directory";
  *canonical = buf;
  return "";
}

}  // namespace tnd::plugin_host
