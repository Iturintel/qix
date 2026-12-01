#include "csrc/server/engine_metrics_page.h"

#include <fcntl.h>
#include <grp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <vector>

namespace tnd {
namespace server {
namespace {

// One line per process, so a broken deployment does not flood the journal.
void log_once(bool& latch, const char* fmt, const char* detail) {
  if (latch)
    return;
  latch = true;
  std::fprintf(stderr, fmt, detail);
}

bool recording_enabled_from_env() {
  const char* e = std::getenv("TND_ENGINE_METRICS_ENABLED");
  if (e == nullptr)
    return true; // production default
  return !(e[0] == '0' && e[1] == '\0');
}

// The tensor-parallel follower rule and the slot path rule live in
// resolve_page_target (below), pure over its arguments so the wiring is
// unit-testable. TND_TP_RANK is set by the launcher for every rank and is
// absent on a single-GPU server; TND_SERVE_SLOT is set by rank_commands to the
// process's index among the rank processes sharing the node.

// How many bytes a lead byte claims, and the legal range of the byte after it.
// The second-byte range is what rejects overlongs, surrogates and > U+10FFFF
// without decoding a code point. Returns 0 for a byte that cannot start a
// sequence at all.
size_t utf8_sequence_len(uint8_t b0, uint8_t* second_lo, uint8_t* second_hi) {
  *second_lo = 0x80;
  *second_hi = 0xBF;
  if (b0 < 0x80)
    return 1;
  if (b0 >= 0xC2 && b0 <= 0xDF)
    return 2;
  if (b0 == 0xE0) {
    *second_lo = 0xA0; // reject overlong 3-byte forms
    return 3;
  }
  if (b0 == 0xED) {
    *second_hi = 0x9F; // reject UTF-16 surrogates
    return 3;
  }
  if ((b0 >= 0xE1 && b0 <= 0xEC) || b0 == 0xEE || b0 == 0xEF)
    return 3;
  if (b0 == 0xF0) {
    *second_lo = 0x90; // reject overlong 4-byte forms
    return 4;
  }
  if (b0 >= 0xF1 && b0 <= 0xF3)
    return 4;
  if (b0 == 0xF4) {
    *second_hi = 0x8F; // reject beyond U+10FFFF
    return 4;
  }
  return 0; // 0x80-0xBF stray continuation, 0xC0/0xC1 overlong, 0xF5-0xFF
}

// Unicode 16.0 §3.9 maximal subparts, as ICU implements it: at each ill-formed
// position consume the longest prefix that could still begin a well-formed
// sequence and emit exactly ONE U+FFFD for it. Never one per byte and never one
// per run — no standard library does this (Go's utf8.DecodeRune returns
// (RuneError, 1), the per-byte behaviour), which is why the rule lives here and
// the Go reader only ever validates.
std::string utf8_sanitize_maximal_subparts(const std::string& in,
                                           bool* changed) {
  static const char kReplacement[3] = {'\xEF', '\xBF', '\xBD'}; // U+FFFD
  std::string out;
  out.reserve(in.size());
  size_t i = 0;
  const size_t n = in.size();
  while (i < n) {
    const uint8_t b0 = static_cast<uint8_t>(in[i]);
    uint8_t lo = 0, hi = 0;
    const size_t want = utf8_sequence_len(b0, &lo, &hi);

    if (want == 1) {
      out.push_back(in[i]);
      ++i;
      continue;
    }
    if (want == 0) {
      out.append(kReplacement, 3); // maximal subpart is the single lead byte
      *changed = true;
      ++i;
      continue;
    }

    // Walk the continuation bytes, stopping at the first one that could not
    // continue this sequence. Whatever we consumed is the maximal subpart.
    size_t have = 1;
    while (have < want && i + have < n) {
      const uint8_t b = static_cast<uint8_t>(in[i + have]);
      const uint8_t exp_lo = (have == 1) ? lo : 0x80;
      const uint8_t exp_hi = (have == 1) ? hi : 0xBF;
      if (b < exp_lo || b > exp_hi)
        break;
      ++have;
    }
    if (have == want) {
      out.append(in, i, want);
    } else {
      out.append(kReplacement, 3);
      *changed = true;
    }
    i += have;
  }
  return out;
}

} // namespace

PageTarget resolve_page_target(const char* slot_env, const char* tp_rank_env,
                               const std::string& base_path) {
  // The tensor-parallel guard first, unchanged: a TP group is one serving
  // instance behind rank 0's port, so a follower never owns a page whatever
  // its slot — the whole group shares rank 0's page.
  if (tp_rank_env != nullptr && !(tp_rank_env[0] == '0' && tp_rank_env[1] == '\0'))
    return {/*owns_page=*/false, base_path};

  // Slot absent or "0" keeps the canonical path, so the Orchestra sidecar
  // keeps finding rank 0's page where it always looked. A malformed value is
  // treated as absent: the launcher writes only decimal digits, so anything
  // else means a foreign writer, and the safest reading is "rank 0".
  if (slot_env != nullptr && slot_env[0] != '\0') {
    bool digits = true;
    for (const char* p = slot_env; *p != '\0'; ++p) {
      if (*p < '0' || *p > '9') {
        digits = false;
        break;
      }
    }
    if (digits) {
      const unsigned long n = std::strtoul(slot_env, nullptr, 10);
      if (n > 0)
        return {/*owns_page=*/true, base_path + ".r" + std::to_string(n)};
    }
  }
  return {/*owns_page=*/true, base_path};
}

// ---------------------------------------------------------------------------
// Startup helpers
// ---------------------------------------------------------------------------

gid_t gid_of_tnd_metrics() {
  const struct group* g = ::getgrnam(kEngineMetricsGroup);
  return (g == nullptr) ? static_cast<gid_t>(-1) : g->gr_gid;
}

bool parse_start_ticks(const std::string& stat_body, unsigned long long* out) {
  *out = 0;
  const size_t close = stat_body.rfind(')');
  if (close == std::string::npos)
    return false;

  // Index 0 of the remainder is field 3, so starttime (field 22) is index 19.
  size_t p = close + 1;
  if (p < stat_body.size() && stat_body[p] == ' ')
    ++p;

  std::vector<std::string> fields;
  std::string cur;
  for (; p < stat_body.size(); ++p) {
    const char c = stat_body[p];
    if (c == ' ') {
      fields.push_back(cur);
      cur.clear();
    } else if (c == '\n' || c == '\0') {
      break;
    } else {
      cur.push_back(c);
    }
  }
  if (!cur.empty())
    fields.push_back(cur);

  if (fields.size() < 20)
    return false;
  const std::string& tok = fields[19];
  if (tok.empty())
    return false;
  for (char c : tok)
    if (c < '0' || c > '9')
      return false;

  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(tok.c_str(), &end, 10);
  if (errno != 0 || end != tok.c_str() + tok.size() || v == 0)
    return false;
  *out = v;
  return true;
}

unsigned long long start_ticks_from_proc_self_stat() {
  std::ifstream in("/proc/self/stat", std::ios::binary);
  if (!in.good())
    return 0;
  std::ostringstream ss;
  ss << in.rdbuf();
  unsigned long long ticks = 0;
  return parse_start_ticks(ss.str(), &ticks) ? ticks : 0;
}

std::string sanitize_model_name(const std::string& raw, bool* transformed) {
  bool changed = false;

  // (a) truncate at the first NUL.
  std::string s = raw;
  const size_t nul = s.find('\0');
  if (nul != std::string::npos) {
    s.resize(nul);
    changed = true;
  }

  // (b) UTF-8 sanitise. This can grow the string, so the length cap is last.
  s = utf8_sanitize_maximal_subparts(s, &changed);

  // (c) an empty label is not a usable series identity.
  if (s.empty()) {
    s = kUnknownModelName;
    changed = true;
  }

  // (d) cap at 255 bytes without splitting a code point. The string is
  // well-formed after (b), so walking back off continuation bytes is enough.
  if (s.size() > kModelNameMaxLen) {
    size_t cut = kModelNameMaxLen;
    while (cut > 0 && (static_cast<uint8_t>(s[cut]) & 0xC0) == 0x80)
      --cut;
    s.resize(cut);
    changed = true;
    if (s.empty()) { // a single code point longer than the cap
      s = kUnknownModelName;
    }
  }

  if (transformed != nullptr)
    *transformed = changed;
  return s;
}

// ---------------------------------------------------------------------------
// EngineMetricsPage
// ---------------------------------------------------------------------------

EngineMetricsPage::EngineMetricsPage(const std::string& model_id,
                                    const PageInit& init) {
  static bool logged_transform = false;
  static bool logged_failure = false;

  bool transformed = false;
  model_name_ = sanitize_model_name(model_id, &transformed);
  if (transformed)
    log_once(logged_transform,
             "[tnd-metrics] model id normalised for the metrics page: %s\n",
             model_name_.c_str());

  // Ownership and path come from one decision, so the page a process opens and
  // the one it logs about are the same. init.path is the base: the production
  // default is kEnginePagePath, the unit seam points at a temp directory.
  const char* tp_rank_env = std::getenv("TND_TP_RANK");
  const PageTarget target =
      resolve_page_target(std::getenv("TND_SERVE_SLOT"), tp_rank_env, init.path);
  path_ = target.path;
  if (!target.owns_page) {
    log_once(logged_failure,
             "[tnd-metrics] tensor-parallel rank %s: rank 0 owns the metrics "
             "page\n",
             tp_rank_env);
    return;
  }

  const bool enabled = recording_enabled_from_env();
  uint32_t flags = 0;
  if (enabled)
    flags |= kFeatureFlagRecordingEnabled;
  if (transformed)
    flags |= kFeatureFlagModelNameTransformed;

  const gid_t gid = init.resolve_gid();
  const unsigned long long start_ticks = init.read_start_ticks();

  // The shared file is the sidecar's input, and one process owns it. When this
  // process cannot own it, it records into a page in its own memory instead,
  // for one of two reasons (why_private()):
  //   shared_file_exists  the O_EXCL create failed with EEXIST: another copy
  //                       without a slot owns the file, or an earlier instance
  // left it (_server
  //                       section 8);
  //   no_shared_file      no tnd-metrics group, unreadable start ticks, or the
  //                       file could not be created (no /run/tnd): a pip
  //                       install, a container without the DEB, macOS, a dev
  //                       or CI host (same plan, section 9, step 6).
  // TND_ENGINE_METRICS_ENABLED=0 still means off: no page, nothing recorded.
  const char* no_file_reason = nullptr; // set when no create was attempted or it failed
  bool page_exists = false;
  if (gid == static_cast<gid_t>(-1)) {
    no_file_reason = "group tnd-metrics missing";
  } else if (start_ticks == 0) {
    no_file_reason = "cannot read process start ticks";
  } else if (!create_and_map(start_ticks, gid, flags, &page_exists)) {
    no_file_reason = page_exists ? "already exists (another copy owns it)"
                                 : "could not be created";
  }

  if (fd_ < 0) {
    if (!enabled) {
      const std::string why = path_ + ": " + no_file_reason;
      log_once(logged_failure,
               "[tnd-metrics] %s and TND_ENGINE_METRICS_ENABLED=0; engine "
               "metrics disabled, inference unaffected\n",
               why.c_str());
      return;
    }
    // One layout-sized block (kEngineMetricsStructureSize = 1,024 bytes; the
    // size is the ABI's, not a tuning value), zeroed and so faulted in here,
    // before any request. Nothing outside this process can read it, so the
    // identity header (magic, pid, generation markers) stays zero.
    private_page_ = std::make_unique<EngineMetricsPageLayout>();
    page_ = private_page_.get();
    why_private_ = page_exists ? kWhyPrivateSharedFileExists : kWhyPrivateNoSharedFile;
    const std::string why = path_ + ": " + no_file_reason + "; this process records its request "
                            "metrics privately (" + why_private_ + ")";
    log_once(logged_failure,
             "[tnd-metrics] %s, in a 1024-byte page in its own memory, served on "
             "GET /metrics; the sidecar reads no page of this process. Its "
             "running, waiting and KV gauges are read from the engine at each "
             "scrape, not published per step, and its token times are one "
             "clock read per step\n",
             why.c_str());
  }

  // Recording is only on once a page exists; the switch never affects creation
  // of the shared file.
  recording_ = enabled;
  sidecar_reads_ = enabled && fd_ >= 0;
}

bool EngineMetricsPage::create_and_map(unsigned long long start_ticks, gid_t gid,
                                      uint32_t feature_flags, bool* page_exists) {
  // Step 3. O_EXCL on the slot-resolved path (path_, set in the ctor): an
  // existing page belongs to a live instance, and rule 15 forbids rewriting
  // one. O_NOFOLLOW refuses a symlinked path.
  const int fd = ::open(path_.c_str(),
                        O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0640);
  if (fd < 0) {
    *page_exists = (errno == EEXIST);
    return false;
  }

  bool ok = false;
  // Everything below either completes or leaves nothing behind: the file was
  // created here and has not been published, so unlinking it is safe.
  do {
    // Step 4.
    if (::fchown(fd, static_cast<uid_t>(-1), gid) != 0)
      break;
    if (::fchmod(fd, 0640) != 0)
      break;

    // Step 5: prove the object we are about to map is the one we intended.
    struct stat st;
    if (::fstat(fd, &st) != 0)
      break;
    if (!S_ISREG(st.st_mode))
      break;
    if (st.st_uid != ::geteuid())
      break;
    if (st.st_gid != gid)
      break;
    if ((st.st_mode & 07777) != 0640)
      break;

    // Step 6, exactly once for the process lifetime.
    if (::ftruncate(fd, static_cast<off_t>(kEngineMetricsStructureSize)) != 0)
      break;

    // Step 7.
    void* addr = ::mmap(nullptr, kEngineMetricsStructureSize,
                        PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED)
      break;

    EngineMetricsPageLayout* p = static_cast<EngineMetricsPageLayout*>(addr);
    // Step 8: zero every byte and fault the page in now, so no request path
    // ever takes the first-touch fault.
    std::memset(p, 0, kEngineMetricsStructureSize);

    // Step 9: begin marker equals the identity it certifies.
    store_relaxed(p->init_generation_begin, start_ticks);

    // Step 10: immutable fields. Metric words are already zero from step 8.
    std::memcpy(p->magic, kEngineMetricsMagic, sizeof(p->magic));
    p->abi_version = kEngineMetricsAbiVersion;
    p->structure_size = kEngineMetricsStructureSize;
    store_relaxed(p->engine_pid, static_cast<uint64_t>(::getpid()));
    store_relaxed(p->engine_start_ticks, start_ticks);
    p->model_name_len = static_cast<uint32_t>(model_name_.size());
    p->feature_flags = feature_flags;
    std::memcpy(p->model_name, model_name_.data(), model_name_.size());

    // Step 11: released last, so a reader that accepts the generation has
    // already seen every field above.
    store_release(p->init_generation_end, start_ticks);

    // Step 12: readiness stays 0 until the workload is past CUDA init.
    page_ = p;
    fd_ = fd;
    ok = true;
  } while (false);

  if (!ok) {
    ::unlink(path_.c_str()); // never-published partial file
    ::close(fd);
  }
  return ok;
}

EngineMetricsPage::~EngineMetricsPage() {
  // Rule 15: never truncate, resize, unlink or replace an initialized page.
  // The file goes with /run/tnd when systemd tears the runtime directory down.
  // A private page is process memory and goes with private_page_.
  if (page_ != nullptr && fd_ >= 0)
    ::munmap(page_, kEngineMetricsStructureSize);
  if (fd_ >= 0)
    ::close(fd_);
  page_ = nullptr;
  fd_ = -1;
}

void EngineMetricsPage::publish_capacity(uint64_t total_blocks,
                                         uint64_t free_blocks) {
  if (page_ == nullptr)
    return;
  store_relaxed(page_->kv_total_blocks, total_blocks);
  store_relaxed(page_->kv_free_blocks, free_blocks);
  store_relaxed(page_->num_requests_running, 0);
  store_relaxed(page_->num_requests_waiting, 0);
}

void EngineMetricsPage::set_workload_ready(bool ready) {
  if (page_ == nullptr)
    return;
  store_release(page_->workload_ready, ready ? 1u : 0u);
}

void EngineMetricsPage::record_terminal(TerminalSlot slot) {
  if (!recording_)
    return;
  // Qualified: the free helper shares this name.
  ::tnd::server::record_terminal(*page_, slot);
}

void EngineMetricsPage::observe_ttft(uint64_t obs_ns) {
  if (!recording_)
    return;
  observe_ttft_ns(*page_, obs_ns);
}

void EngineMetricsPage::observe_tpot(uint64_t obs_ns) {
  if (!recording_)
    return;
  observe_tpot_ns(*page_, obs_ns);
}

void EngineMetricsPage::observe_e2e(uint64_t obs_ns) {
  if (!recording_)
    return;
  observe_e2e_ns(*page_, obs_ns);
}

void EngineMetricsPage::publish_gauges(uint64_t running, uint64_t waiting,
                                       uint64_t total_blocks,
                                       uint64_t free_blocks) {
  if (!recording_)
    return;
  store_relaxed(page_->num_requests_running, running);
  store_relaxed(page_->num_requests_waiting, waiting);
  store_relaxed(page_->kv_total_blocks, total_blocks);
  store_relaxed(page_->kv_free_blocks, free_blocks);
}

void EngineMetricsPage::publish_prefix_cache(uint64_t queries, uint64_t hits) {
  if (!recording_)
    return;
  // Stored, not accumulated: the engine owns the running totals and hands us a
  // snapshot, so a store keeps the page a faithful mirror rather than a second
  // counter that could drift from it.
  store_relaxed(page_->prefix_cache_queries, queries);
  store_relaxed(page_->prefix_cache_hits, hits);
}

EngineMetricsSnapshot EngineMetricsPage::snapshot() const {
  EngineMetricsSnapshot s;
  if (!recording_)
    return s;
  s.recording = true;
  const EngineMetricsPageLayout& p = *page_;
  // Counters first, histograms after (see the header).
  for (size_t i = 0; i < kNumTerminalSlots; ++i)
    s.terminal_counters[i] = load_relaxed(p.terminal_counters[i]);
  for (size_t i = 0; i < kTtftBins; ++i)
    s.ttft_bins[i] = load_relaxed(p.ttft_bins[i]);
  s.ttft_sum_ns = load_relaxed(p.ttft_sum_ns);
  for (size_t i = 0; i < kTpotBins; ++i)
    s.tpot_bins[i] = load_relaxed(p.tpot_bins[i]);
  s.tpot_sum_ns = load_relaxed(p.tpot_sum_ns);
  for (size_t i = 0; i < kE2eBins; ++i)
    s.e2e_bins[i] = load_relaxed(p.e2e_bins[i]);
  s.e2e_sum_ns = load_relaxed(p.e2e_sum_ns);
  s.num_requests_running = load_relaxed(p.num_requests_running);
  s.num_requests_waiting = load_relaxed(p.num_requests_waiting);
  s.kv_total_blocks = load_relaxed(p.kv_total_blocks);
  s.kv_free_blocks = load_relaxed(p.kv_free_blocks);
  s.prefix_cache_queries = load_relaxed(p.prefix_cache_queries);
  s.prefix_cache_hits = load_relaxed(p.prefix_cache_hits);
  return s;
}

void EngineMetricsPage::zero_request_gauges() {
  if (!recording_)
    return;
  store_relaxed(page_->num_requests_running, 0);
  store_relaxed(page_->num_requests_waiting, 0);
}

} // namespace server
} // namespace tnd
