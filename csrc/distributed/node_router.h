#pragma once

// tnd-node-router: one endpoint in front of N independent copies of tnd.serve
// on one node (one copy per GPU, tnd-server@<gpu>.service).
//
// It replaces python/tnd/dp_router.py for that job: a single Python process that
// copied every streamed byte of all N copies under one interpreter lock. This is
// C++ (cpp-httplib), streams each upstream chunk to the client as it arrives,
// and keeps dp_router's routing policy:
//
//   * PREFIX AFFINITY. A request's prefix signature (sha1 of its shared leading
//     context, the same text python/tnd/router.py:prefix_signature hashes) maps
//     to a copy by rendezvous (HRW) hashing over ALL copies, so requests that
//     share a prefix land on the copy that has it cached.
//   * LEAST-INFLIGHT FALLBACK. When the affine copy has at least `shed_floor`
//     requests in flight AND more than `watermark` x the live median, the
//     request goes to the least-loaded live copy instead.
//   * A DEAD COPY. Copies share nothing, so by default (`--on-dead reroute`) a
//     request affine to a dead copy goes to the least-loaded live copy and is
//     served. `--on-dead fail` keeps dp_router's expert-parallel rule instead
//     (502 naming the copy), for a group whose ranks cannot serve alone.
//
//   * SESSION ROUTING (`--route-key session`; the default since 2026-11-25). The
//     prefix signature hashes every turn but the last, so it changes on every
//     turn of a multi-turn conversation and each turn lands on another copy.
//     The session key (python/tnd/router.py:session_key) hashes what stays
//     fixed: the x-session-id header, else the user field + the first system
//     and first user message. A new conversation goes to the less loaded of its
//     top `session_choices` HRW copies, unless another live copy carries fewer
//     requests in flight: then to the least loaded (HRW order between equals;
//     nothing is cached for a new conversation anywhere). It stays pinned there
//     (idle TTL, LRU cap); an overloaded pinned copy re-pins it once to the
//     least-loaded copy.
//     Design: the session router.
//     Under expert parallelism (`--group-size` k > 1, the upstreams group by
//     group) the re-pin goes only to a rank of ANOTHER live lockstep group: the
//     ranks of one group run every step together, so moving a session inside
//     its group saves no step time and costs a full re-prefill (4x B300 EP4,
//     q_mt4, 2026-11-23: 11 in-group re-pins re-computed 160,653 tokens). With
//     no such rank the session stays and the route says `session-group-held`.
//     Design: the EP group pin.
//
//   * SEATS (F2.2; off unless TND_ROUTER_SEATS=1 or the config sets it). When
//     every live rank reports `seats` (+ `host_seats` unless VRAM-only), a
//     pinned session that is resident, or whose rank has a free seat, keeps its
//     rank; a new session goes to the rank with the most signed free seats,
//     ties by the least pending prompt chars, then HRW. A full EP rank keeps
//     its session (a sibling shares every step), while a dead group recovers
//     outside itself. One live rank without a budget keeps the legacy rule.
//     F4.3: a returning session whose blocks are not resident prefers its
//     previous rank when that rank reports free `host_seats` and the priced
//     host restore is cheaper than the re-prefill; a restore priced above the
//     prefill drops the preference (the roomiest rank takes the turn, as
//     before). The preference never overrides capacity: it keeps the pinned
//     rank only while that rank has a free seat of its own, and an unmeasured
//     price never moves a session.
//     Design: router seats and KV admission.
//
//   * LOAD ROUTING (`--route-key load`), for expert-parallel groups. The
//     upstreams are `group_size` ranks per group, listed group by group; every
//     rank of a group steps in lockstep, so a group serves only while all its
//     ranks are live, and each rank must pass one health probe before it counts.
//     A chat with no live pin goes to the rank with the least prompt work still
//     waiting for a first byte, among the ranks within kActiveSlack requests of
//     the least busy one (tnd.ep_router's `pick`), and is pinned there. A pinned
//     chat's follow-ups always go to its rank, under any load; when that rank's
//     group is not live, `--on-dead fail` answers 502 and keeps the pin.
//     `--route-key pending` is the same without the in-flight window: a new chat
//     goes to the rank with the least waiting prompt work, then the fewest in
//     flight (the first tnd.ep_router rule, kept to measure the window against).
//
//   * START-UP GATE. A router with more than one copy answers "not ready"
//     (503 on /health, /v1/models and every request, with a Retry-After) until
//     every copy has passed a health probe once. A client that polls the router
//     and starts as soon as it answers would otherwise pin every conversation
//     to the first copy up (2026-11-17, 4x B300: 120 of 120 sessions on one
//     copy). The gate opens early for a copy whose process has exited (the
//     launcher passes the pids) and at the start-up deadline, which names the
//     copies still missing. Once open it never closes again: after that, a copy
//     that goes down follows `--on-dead`.
//   * COLD RE-PIN. A pinned conversation with no first byte yet on its copy has
//     no cached prefix there. When a copy comes UP after the pin was made and
//     carries fewer requests in flight, the conversation's next request moves
//     to it (`session-cold-repin`, `load-cold-repin`).
//
// A client that closes its connection mid-stream is noticed within
// kClientCheckMs, and the router then closes the upstream connection at once,
// so the copy can abort the request and free its KV blocks.
//
// Every routed request logs a `route` line with the per-rank state its pick saw
// and one `done` line when it ends; every kStatsIntervalS with traffic, a
// `stats` line per router. No line carries prompt text.
//
// GET /health returns dp_router's JSON shape ({"status","world","live",
// "inflight_total","ranks":[...]}), so scripts that read `.live` keep working.
//
// GET /metrics asks every copy not marked dead for its /metrics and answers one
// Prometheus body: each copy's series under engine="<copy>" (tnd_copy="<copy>"
// where a series has no engine label), then the router's own gauges
// (node_router_metrics.h). It is not behind the start-up gate.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/distributed/node_router_fds.h" // kNodeRouterHttpThreads

// The ADMISSION table (include/tnd/plugin/admission.h); only a pointer to it
// crosses this header.
struct tnd_admission_v1;

namespace tnd {
namespace distributed {

// sha1 of `s`, lowercase hex (40 chars).
std::string node_sha1_hex(const std::string &s);
// First 8 bytes of sha1(s), big-endian: the rendezvous score
// (dp_router.py: int.from_bytes(sha1(...)[:8], "big")).
uint64_t node_sha1_u64_be(const std::string &s);
// (prefix key, estimated prefix tokens) for an OpenAI request body. ("", 0)
// when the body does not parse or has no text.
std::pair<std::string, int> node_prefix_signature(const std::string &json_body);
// Chat `content` as one string (python/tnd/router.py:canon_content): strings as
// they are; a list joins with "\n" its strings and the text of {"type":"text"}
// parts, other parts as compact JSON with sorted keys; null is "".
std::string node_canon_content(const nlohmann::json &content);
// (session key, estimated prompt tokens) for an OpenAI request body and its
// x-session-id header value (python/tnd/router.py:session_key). ("", 0) when
// neither carries anything usable.
std::pair<std::string, int> node_session_key(const std::string &json_body,
                                             const std::string &session_header = "");
// Prompt characters of an OpenAI request body, counted as tnd.ep_router's
// prompt_size counts them: a `prompt` string is its code points; a `prompt` list
// adds the code points of each string and 1 for anything else; otherwise the
// code points of each message's `content`. Non-string content counts its
// compact JSON, where Python counts str(); null is 4 either way. 0 for a body
// that is not a JSON object.
int64_t node_prompt_chars(const std::string &json_body);

enum class RouteKey { kPrefix, kSession, kLoad, kPending };

enum class OnDead { kReroute, kFail };

// F2.3 bounded FIFO holding (TND_ROUTER_SEATS=1 only): the outcome of one
// decide_session_held call.
//   kGranted  - the request was placed and admitted; the route is real.
//   kHeld     - the request joined the hold queue (reason "held").
//   kOverflow - the worker budget cannot take another hold (reason
//               "held-overflow"): answer 503 at once.
//   kStopped  - the router is stopping (reason "held-stopped").
enum class SeatGrant { kGranted, kHeld, kOverflow, kStopped };

// A held request never waits longer than this (monotonic, from its enqueue).
constexpr double kHoldMaxWaitS = 30.0;
// Two HTTP workers are reserved for the requests already resident and for
// health probes, so a full hold queue never starves /health or a live
// resident's turn.
constexpr int kHoldReserve = 2;

// Load routing keeps every rank whose in-flight count is within this many of
// the least busy one as a candidate (tnd.ep_router.ACTIVE_SLACK).
constexpr int kActiveSlack = 2;
// No in-flight window: `--route-key pending`.
constexpr int kNoActiveSlack = -1;
// Seconds between two `stats` lines.
constexpr double kStatsIntervalS = 10.0;
// Default start-up deadline: the router waits this long for every copy to come
// UP before it serves with the copies it has. 3600 s, twice the 1800 s systemd
// gives one per-GPU copy (scripts/systemd/tnd-server@.service): N copies load
// weights at once over one disk, and four DeepSeek-V4-Flash copies on a 4x B300
// took 1,421 to 1,810 s from process start to UP (2026-11-17/18, autobench runs
//). At 1800 s the gate would have opened with
// two of those four copies still loading, which is the race it exists to stop.
constexpr double kDefaultReadyDeadlineS = 3600.0;
// How often a stream waiting for its next upstream chunk checks that its client
// is still connected.
constexpr int kClientCheckMs = 200;
// F2.8: how many hold waits the percentiles keep.
constexpr size_t kHoldSamples = 512;

struct NodeRoute {
  int copy = -1;      // chosen copy; -1 => answer 502
  std::string reason; // "hash" | "fallback" | "dead-rerouted" | "dead-excluded" | "none-live"
                      // | "session" | "session-new" | "session-repin"
                      // | "load-new" | "load-keyless" | "not-ready"
                      // | "session-cold-repin" | "load-cold-repin"
                      // | "session-group-held" (over the watermark, no rank
                      //   outside its lockstep group to move to)
  int hashed = 0;     // the copy the prefix is affine to; for load routing the
                      // pinned copy, or the first rank not live on "not-ready"
  int64_t charged = 0; // prompt chars added to the copy's pending work (load
                       // routing, and session routing with seats on)
  std::string why;      // load routing, no copy: "rank R: <probe reason>" of a rank not live
  // The per-copy state the decision saw, before this request was counted:
  // in-flight requests, live (passed its last probe), and for load routing the
  // pending prompt chars. Empty when no copy was chosen.
  std::vector<int> seen_inflight;
  std::vector<int64_t> seen_pending;
  std::vector<bool> seen_live;
  // Load routing, a new chat: the in-flight window dropped the rank with the
  // least pending work (the pick without the window differs).
  bool window_override = false;
  // This admission's settle ticket: settle(copy, seat_id) ends it and
  // decrements that copy's in-flight count exactly once; 0 = the route
  // admitted nothing (refused), so settling it is a no-op.
  uint64_t seat_id = 0;
  // The hold generation this decision saw. wait_for_hold_change() needs it, or
  // a settle landing between the decision and the wait is lost and the head
  // sleeps to its deadline with a seat free.
  uint64_t hold_gen = 0;
};

// The fields a `route` log line carries after reason=: " chars=<charged>" (load
// and pending), " ranks=r:inflight[/pending][!],..." (the state the decision saw;
// "!" = not live), and " override=1" under load when the in-flight window
// changed the pick.
std::string node_route_fields(const NodeRoute &route, RouteKey key);

// F4.3: prices for the returning-session host-restore tie-break. The router's
// /health snapshot carries no per-block or per-token price today, so they are
// policy inputs; every field defaults to 0 (unmeasured), and an unmeasured
// price never moves a session (no microseconds are hard-coded here).
// `restore_us_per_block` is the host tier's measured restore time of one KV
// block, `prefill_us_per_token` a rank's measured prefill time of one prompt
// token, and `block_tokens` the KV block size in tokens (serve's --block-size).
struct SeatPrices {
  double restore_us_per_block = 0.0;
  double prefill_us_per_token = 0.0;
  int64_t block_tokens = 0;
};

// Thread-safe. decide() counts the request against the chosen copy; settle()
// ends that admission by its seat ticket when the request finishes.
class NodeRouterPolicy {
public:
  // `group_size` ranks per group (copies must divide evenly); 1 = every copy is
  // its own group. `start_unverified` marks every copy not live until its first
  // successful probe (mark_alive), so no request is placed before it.
  NodeRouterPolicy(int copies, double watermark = 2.0, int shed_floor = 8,
                   OnDead on_dead = OnDead::kReroute, int session_choices = 2,
                   double session_ttl_s = 1800.0, size_t session_cap = 1000000,
                   int group_size = 1, bool start_unverified = false,
                   int active_slack = kActiveSlack, bool seats_enabled = false,
                   bool seats_vram_only = false);

  int copies() const { return copies_; }
  int session_choices() const { return session_choices_; }
  int group_size() const { return group_size_; }
  int active_slack() const { return active_slack_; }
  int hash_of(const std::string &key) const;
  // The k copies with the highest HRW scores, best first; [0] == hash_of(key).
  std::vector<int> top_ranks(const std::string &key, int k) const;
  NodeRoute decide(const std::string &key);
  // Sticky placement of conversation `key` (dp_router.py:decide_session).
  // `now_s` < 0 reads the steady clock; tests pass a time. An empty key routes
  // as decide() does. With seats on, `prompt_chars` is added to the chosen
  // copy's pending work (`out.charged`); with seats off it is ignored. The
  // caller clears the charge with clear_pending() at the first response byte.
  NodeRoute decide_session(const std::string &key, double now_s = -1.0,
                           int64_t prompt_chars = 0);
  // F2.3 bounded FIFO holding, the proxy's entry for session routing with
  // seats on (TND_ROUTER_SEATS=1; decide_session stays the placement
  // primitive and may still return an over-budget rank). Under one
  // hold_mu_ + mu_ section: a live resident, a rank with a free seat, or any
  // placement decide_session makes while the worker budget allows it is
  // granted at once, admitted (real seat_id, charged prompt chars) and
  // returned with its own reason (session / session-new /
  // session-group-held / session-repin). A new full-budget session instead
  // joins the node-wide FIFO: reason "held", copy -1, seat_id 0, charged 0;
  // the caller waits on hold_cv_ (a settle/timeout/stop wakes it) and calls
  // this again to re-run its own grant check, or cancel_held(key) to leave.
  // "held-overflow": the active-forward budget (every outstanding forwarding
  // request + the holds already queued + this one) would pass the HTTP worker
  // pool minus kHoldReserve, or the pool is <= kHoldReserve; answer 503 at
  // once. "held-stopped": the router is stopping. `now_s` < 0 reads the
  // steady clock.
  NodeRoute decide_session_held(const std::string &key, uint64_t hold_id,
                                double now_s = -1.0, int64_t prompt_chars = 0);
  // Waits until any hold state changes (a settle, grant, cancel or stop) or
  // `deadline_s` passes; returns false when the deadline passed or the router
  // is stopping, so the caller answers instead of waiting again. No lock is
  // held on return. `deadline_s` is steady-clock seconds.
  bool wait_for_hold_change(double deadline_s, uint64_t seen_gen);
  // Removes conversation `key`'s hold-queue entry (a client that hung up, the
  // 30 s deadline, stop()); no-op when it holds nothing. Under the locks; a
  // waiter whose entry was removed sees the queue without it on its next
  // grant check. Does not touch an already-granted admission: that goes
  // through settle() by its seat ticket, as before.
  // `timed_out`: the wait ended at its deadline, not because the client left or
  // the request was served elsewhere. Counted in `seat_timeouts`.
  void cancel_held(uint64_t hold_id, bool timed_out = false);
  // F2.8: what the hold queue has been doing since start.
  struct HoldStats {
    int64_t held = 0;          // waiting right now
    int64_t granted = 0;       // tickets that got a seat
    int64_t seat_timeouts = 0; // waits that ended at their deadline
    int64_t seat_overflows = 0;// requests refused because the queue was full
    double wait_p50_ms = 0.0;  // over the last kHoldSamples grants and timeouts
    double wait_p99_ms = 0.0;
  };
  HoldStats hold_stats() const;
  // The conversation at the head of the hold queue, for observations.
  std::string hold_head_key() const;
  // The effective HTTP worker count, resolved once at start-up; caps new
  // holds at workers - kHoldReserve - active forwards. Not calling it (tests
  // that drive the policy directly) keeps the default, 0: every hold is
  // refused at once, so direct decide_session callers never wait.
  void set_hold_limits(int64_t http_threads);
  // Hold-queue entries waiting for a seat, for observations.
  size_t held_count() const;
  // F2.3: NodeRouter::stop() ends every hold: the entries go, the waiters see
  // kStopped on their next check, and no new entry joins.
  void stop_holds();
  // The hold-queue deadline origin of `key` (steady-clock seconds), or -1
  // when it holds nothing; the proxy bounds the wait by kHoldMaxWaitS from it.
  double held_since_s(uint64_t hold_id) const;
  double hold_enqueued_locked(uint64_t hold_id) const;
  // Records one rank's seat capacity from its /health snapshot. `reported`
  // false, a negative count, or a count that does not fit int64_t marks the
  // rank's budget unreported; one missing budget on a live rank keeps every
  // decision on the legacy selection. Budget = seats + host_seats (saturating
  // at INT64_MAX), or seats alone with seats_vram_only.
  void update_rank_load(int copy, bool reported, int64_t seats, int64_t host_seats);
  // F4.3: sets the restore-vs-reprefill prices used by the returning-session
  // tie-break; any non-positive field leaves the prices unmeasured.
  void set_seat_prices(const SeatPrices &prices);
  // The prices in force (all zero = unmeasured, the rule inert).
  SeatPrices seat_prices() const;
  // Load placement of conversation `key` with `prompt_chars` of prompt. A live
  // pin is followed whatever the load; a chat with no live pin (unseen, idle
  // past the TTL, evicted, or an empty key) is placed by the load rule and, when
  // keyed, pinned. Every call first drops the pins idle past the TTL. Adds the
  // returned `charged` chars to the copy's pending work; call clear_pending()
  // once with them, at the first response byte.
  NodeRoute decide_load(const std::string &key, int64_t prompt_chars, double now_s = -1.0);
  void clear_pending(int copy, int64_t chars);
  // Per-group liveness and per-copy pending prompt chars, for /health; and the
  // per-copy live pins.
  nlohmann::json load_state() const;
  size_t session_count() const;
  std::vector<int> live_pins() const;
  // Per-copy resident sessions: sessions with at least one unsettled admission
  // on the copy, or whose last settlement on it was within 4x the router's
  // moving-average inter-turn gap (unsettled admissions only before the EMA has
  // samples). `now_s` < 0 reads the steady clock.
  std::vector<int> live_residents(double now_s = -1.0) const;
  // Ends one admission by its seat ticket: reads `{copy, session_key}` from the
  // unsettled ledger and decrements `inflight_[copy]` (and updates residency)
  // for the ledger's copy, never a caller-supplied copy. A second settle with
  // the same ticket is a no-op. `now_s` < 0 reads the steady clock. The two-arg
  // overload compares `copy` with the ledger entry, logs one warning on
  // mismatch, and still settles the ledger's copy.
  void settle(uint64_t seat_id, double now_s = -1.0);
  void settle(int copy, uint64_t seat_id, double now_s = -1.0);
  // A request ended (`ok` = the client took the full answer), for the `stats`
  // line. `copy` < 0 (refused) marks traffic and charges no rank.
  void note_done(int copy, bool ok);
  // The `stats` line ("stats ranks=r:inflight/pending/done/errors,...") once
  // kStatsIntervalS have passed since the last one and a request started or
  // ended meanwhile; "" otherwise. done/errors count since the last line.
  // `now_s` < 0 reads the steady clock.
  std::string stats_line(double now_s = -1.0);
  void mark_dead(int copy, const std::string &why);
  // The router could not open a socket (EMFILE, ENFILE, ENOBUFS, ENOMEM): its own fault, not the
  // copy's. Counted in /health `router_local_socket_errors` and the stats line; no copy changes
  // state.
  void note_local_socket_error();
  uint64_t local_socket_errors() const { return local_socket_errors_.load(); }
  // Waits until a request ends (its sockets close) or `max_ms` pass, whichever is first. A forward
  // that hit a local socket error waits here before it tries again.
  void wait_for_a_request_to_end(int max_ms);
void mark_alive(int copy);
  // A successful probe's publication: the mark-alive transition and the fresh
  // /health seat budget are applied under one policy lock, so a recovered rank
  // can never become eligible with the capacity of its previous incarnation
  // (mark_dead cleared it). `reported` false (a malformed snapshot) leaves
  // the rank alive but unbudgeted, which keeps decisions on the legacy rule.
  void probe_alive_with_load(int copy, bool reported, int64_t seats, int64_t host_seats);
  bool is_dead(int copy) const;
  int live() const;
  nlohmann::json health() const;

  // Start-up gate (see the header comment). A policy is ready from the start
  // until arm_ready_gate() is called; with one copy the call does nothing, so a
  // one-copy router serves exactly as it did before the gate existed.
  // `now_s` < 0 reads the steady clock.
  void arm_ready_gate(double deadline_s, double now_s = -1.0);
  // Lock-free: the per-request check.
  bool ready() const { return ready_.load(std::memory_order_acquire); }
  // Opens the gate when every copy has been UP once (copies whose process
  // exited first are not waited for), or at the deadline with at least one
  // copy UP. Logs the decision once. Returns ready().
  bool check_ready(double now_s = -1.0);
  // The copy's process exited. Before the gate opens it is no longer waited
  // for; after, it changes nothing (the probe marks the copy down).
  void mark_exited(int copy);
  // "1 of 4 copies up; waiting for copies 0,1,2; start-up deadline in 1795 s".
  std::string readiness_text(double now_s = -1.0) const;
  // The gate's state for /health: {"ready","up","copies","waiting","exited"}.
  nlohmann::json readiness() const;
  // The first response byte of a request on `copy` for conversation `key`:
  // from now on the conversation has cached state there and is never cold-re-pinned.
  void note_first_byte(const std::string &key, int copy);

private:
  struct Session {
    int copy;
    double last_seen;
    std::list<std::string>::iterator lru;
    int64_t last_chars = 0; // load routing: prompt chars of the previous turn
    bool warm = false;      // a first byte arrived on `copy`
    uint64_t up_seen = 0;   // up_events_ when the pin was last placed or checked
  };
  struct SeatEntry {
    int copy;
    std::string key;
  };
  struct IdleResident {
    double last_settle_s;
    std::string key;
    int copy;
  };
  struct ResidentCopyState {
    int unsettled = 0;
    double last_settle_s = -1.0;
    bool counted = false;
    bool in_idle_list = false;
    std::list<IdleResident>::iterator idle_it;
  };
  struct ResidentSession {
    double last_settle_any_s = -1.0;
    std::vector<ResidentCopyState> by_copy;
  };

  // Seats (F2.2): whether every live eligible rank reported a valid budget.
  // Eligible means live, and under EP a rank of a live lockstep group.
  bool seats_usable_locked() const;
  bool rank_eligible_locked(int r) const;
  int64_t seat_free_locked(int r) const;
  // The legacy fallback's candidate rule: a live rank, except seats-on under
  // EP, where a healthy rank of a dead group is as dead as its sibling (the
  // whole lockstep group is out). Flag-off keeps the per-rank rule exactly.
  bool fallback_eligible_locked(int r) const;
  // Seat budget from a rank's report (reset when unreported or invalid) and
  // the mark-alive UP transition; probe_alive_with_load runs both under one
  // lock so a recovered rank never mixes its new liveness with an old budget.
  void set_seat_budget_locked(int copy, bool reported, int64_t seats, int64_t host_seats);
  bool seat_prices_measured_locked() const;
  bool host_restore_preferred_locked(int r, int64_t tokens) const;
  void mark_alive_locked(int copy);
  bool resident_on_locked(const std::string &key, int r) const;
  // Highest signed free seat, then the lowest pending_ chars, then `order`
  // (HRW). `skip_group` excludes one lockstep group (-1 keeps all); a rank
  // without a budget is never a candidate. -1 when no rank remains.
  int seat_pick_locked(const std::vector<int> &order, int skip_group) const;
  int least_loaded_live_locked() const;
  // The least loaded live rank of a live group other than `pinned`'s; -1 if
  // none. With group_size_ 1 every copy is its own group: any live copy but
  // `pinned`.
  int least_loaded_outside_group_locked(int pinned) const;
  bool over_watermark_locked(int copy) const;
  void pin_locked(const std::string &key, int copy, double now_s);
  void unpin_locked(std::unordered_map<std::string, Session>::iterator it) const;
  double resolve_now_locked(double now_s) const;
  void sweep_expired_sessions_locked(double now_s) const;
  void drop_idle_residents_on_unpin_locked(const std::string &key) const;
  void expire_idle_residents_locked(double now_s) const;
  void settle_locked(uint64_t seat_id, double now_s, const int *expected_copy);
  bool group_live_locked(int copy) const;
  // "rank R: <reason>" for the first rank of `copy`'s group that is not live.
  std::string first_down_locked(int copy) const;
  // `slack` < 0: no in-flight window. Exact ties on (pending, in flight) go to
  // the fewest live pins, then the highest sha1(key#rank); with no key, to the
  // first tied rank from keyless_start_.
  int load_pick_locked(int slack, const std::string &key) const;
  void snapshot_locked(NodeRoute &out, bool with_pending) const;
  // Charges `copy` for one admitted request of `key` and mints its seat ticket.
  // `is_session` is true for session/keyed-load routing so inter-turn gaps are
  // sampled only across turns of a session, not prefix-hash or keyless traffic.
  uint64_t admit_locked(int copy, const std::string &key, bool is_session);
  // A cold pin's destination: the least loaded copy other than `pinned` that
  // came UP after the pin was last checked, is live (its whole group under
  // load routing, and not in `pinned`'s own group) and has fewer requests in
  // flight than `pinned`; -1 if none.
  int cold_repin_target_locked(const Session &s, int pinned, bool by_group) const;
  std::string waiting_list_locked() const;
  // F2.3 hold queue. Everything runs under hold_mu_ and then mu_ (that order,
  // everywhere): the cap reads inflight_ under mu_, and a grant is one atomic
  // decide_session_locked placement + admission, never with a socket in hand.
  int64_t active_forwards_locked() const;
  // holds_ lookups and removal under hold_mu_.
  // Wakes every waiter. It takes hold_mu_ itself (a _locked helper here expects
  // the caller to hold that lock), so it MUST be called with mu_ released.
  void bump_holds();
  int64_t seat_total_locked() const;     // live seat budgets, summed
  int64_t resident_total_locked() const; // conversations resident on a rank
  bool hold_queued_locked(uint64_t hold_id) const;
  bool hold_head_locked(uint64_t hold_id) const;
  void hold_erase_locked(uint64_t hold_id);
  // decide_session without the lock: the placement pass over the seat rules,
  // returning copy/reason only. Called under mu_ by decide_session and by
  // decide_session_held's grant path.
  NodeRoute decide_session_locked(const std::string &key, double now_s,
                                  int64_t prompt_chars);
  // decide_session_locked's admission tail (pin, seat ticket, prompt charge),
  // under mu_; used by decide_session and decide_session_held's grant path.
  NodeRoute admit_route_locked(const NodeRoute &placement, const std::string &key,
                               double now_s, int64_t prompt_chars);

  const int copies_;
  const double watermark_;
  const int shed_floor_;
  const OnDead on_dead_;
  const int session_choices_;
  const double session_ttl_s_;
  const size_t session_cap_;
  const int group_size_;
  const int active_slack_;
  const bool seats_enabled_;
  const bool seats_vram_only_;
  mutable std::mutex mu_;
  std::vector<int> inflight_;
  std::vector<int64_t> pending_; // load routing: prompt chars not yet answered
  // Per rank, the seat budget it last reported; nullopt = unreported. Signed
  // free = *seat_budget_[r] - residents_[r] (a resident may overdraw, never
  // pre-empted). Guarded by mu_.
  std::vector<std::optional<int64_t>> seat_budget_;
  std::vector<int64_t> host_free_seats_; // reported free host-tier seats; 0 when vram-only
  SeatPrices seat_prices_;               // F4.3: restore vs re-prefill prices; guarded by mu_
  std::vector<std::string> dead_; // non-empty = dead, with the reason
  std::vector<int> done_, errors_;  // since the last `stats` line
  bool active_ = false;             // a request started or ended since then
  double last_stats_s_ = -1.0;
  mutable std::list<std::string> lru_; // pinned keys, least recently used first
  mutable std::unordered_map<std::string, Session> sessions_;
  mutable std::vector<int> pins_;      // per copy: the entries of sessions_ pinned to it
  mutable std::vector<int> residents_; // per copy: distinct sessions holding a resident seat
  // Seat tickets: one monotonic id per admitted request, mapped to the copy and
  // session key it was admitted for. settle() looks up and erases the id under
  // mu_, so the ledger is authoritative for both the rank and the resident
  // session, and a second settle with the same id is a no-op.
  uint64_t seat_seq_ = 0;
  std::unordered_map<uint64_t, SeatEntry> unsettled_seats_;
  mutable std::unordered_map<std::string, ResidentSession> resident_sessions_;
  // Settled resident (key, copy) pairs ordered by last_settle_s, so idle
  // expiry beyond 4x inter_turn_gap_ema_s_ runs in O(1) amortized time.
  mutable std::list<IdleResident> idle_residents_;
  // EMA (weight 1/16) of the reply-to-next-turn gap: a keyed session's next
  // admission that does not overlap an unsettled turn samples the gap from its
  // previous settlement (reply), as scheduler_core.h's idle rule does. The
  // generation itself is never part of the gap. Before its first sample, only
  // unsettled admissions contribute to residency.
  double inter_turn_gap_ema_s_ = -1.0;
  mutable double last_injected_s_ = -1.0;
  int keyless_start_ = 0; // load routing: where a keyless request's tie scan starts
  // Start-up gate.
  std::atomic<bool> ready_{true};
  std::vector<bool> ever_up_;  // passed a probe at least once
  std::vector<bool> exited_;   // the launcher saw the copy's process exit
  double gate_start_s_ = 0.0;
  double gate_deadline_s_ = 0.0;
  int last_up_logged_ = -1;    // `starting` line: the up count it last showed
  bool no_copy_warned_ = false;
  // Copy UP transitions so far, and per copy the count at its latest one.
  uint64_t up_events_ = 0;
  std::vector<uint64_t> up_seq_;
  std::atomic<uint64_t> local_socket_errors_{0};
  uint64_t local_logged_ = 0; // local_socket_errors_ at the last stats line; guarded by mu_
  std::mutex ended_mu_;
  std::condition_variable ended_cv_;
  // F2.3 bounded FIFO holding (see decide_session_held). One entry per held
  // conversation key: a re-check of an existing waiter refreshes nothing
  // (its place in the FIFO is its first enqueue's), and an entry leaves only
  // by a grant, cancel_held or stop_holds. hold_cv_ wakes every waiter after
  // each settle, grant, cancel and stop, so each re-runs its own check.
  struct HeldTicket {
    uint64_t id = 0;         // one per client request, like a seat ticket
    std::string key;         // the conversation, for logs and observations
    double enqueued_s = 0.0; // the FIRST enqueue: the 30 s deadline's origin
  };
  mutable std::mutex hold_mu_;
  mutable std::condition_variable hold_cv_;
  // Bumped on every wakeup reason (grant, cancel, settle, stop). Atomic so the
  // settle path (which holds mu_) can bump it without taking hold_mu_, which
  // would invert the hold_mu_ -> mu_ order.
  std::atomic<uint64_t> hold_gen_{0};
  // F2.8 counters and the wait samples behind the percentiles. Guarded by
  // hold_mu_; read before mu_ is taken (see bump_holds).
  std::deque<double> hold_waits_ms_;
  int64_t holds_granted_ = 0;
  int64_t seat_timeouts_ = 0;
  int64_t seat_overflows_ = 0;
  std::deque<HeldTicket> holds_; // guarded by hold_mu_
  int64_t hold_threads_ = 0;     // effective HTTP worker count; 0 = never set
  bool holds_stopped_ = false;   // stop(): no entry joins, no waiter grants
};

// One health probe of one copy. kLocal: the router could not open the probe's socket (its own
// descriptor limit); the copy's state is left as it was.
// kUnknown: the copy took the connection and did not answer within probe_timeout_s. That is
// saturation, not death, so the caller must leave the copy's state alone.
enum class ProbeResult { kUp, kDown, kLocal, kUnknown };

// Consecutive unanswered probes before a copy is marked DOWN. One is too few: a saturated
// engine serves /health behind every open stream, and the router's own probe timeout fires
// first. (2 replicas, cell c512, 256 streams per engine on a 256-worker
// pool) lost 437 probe answers that way, marked both copies DOWN, and re-routed 601 sessions
// to a copy whose KV did not hold them: 48 % of returning turns re-prefilled in full.
constexpr int kProbeUnansweredBeforeDown = 2;

// Per-rank load snapshot parsed from a copy's 200 /health answer.
// `reported` is false before any probe or when the keys are absent or malformed.
struct RankLoad {
  struct KvAdmission {
    bool lpm = false;
    bool fit_cap = false;
    bool stay_set = false;
    double stay_rounds = 0.0;
    int64_t host_tier_slots = 0;
    // F4.3 prices, as the rank reports them (0 = unmeasured).
    double restore_us_per_block = 0.0;
    double prefill_us_per_token = 0.0;
    int64_t block_tokens = 0;
    std::optional<std::string> layout;
  };
  bool reported = false;
  int64_t seats = 0;
  int64_t host_seats = 0;
  int64_t kv_free_blocks = 0;
  int64_t host_free_blocks = 0;
  int64_t waiting = 0;
  int64_t conversations = 0;
  KvAdmission kv_admission;
};

struct NodeRouterConfig {
  std::vector<std::string> upstreams; // "http://host:port", one per copy
  std::string host = "127.0.0.1"; // loopback unless --host says otherwise
  int port = 8080;
  double watermark = 2.0;
  int shed_floor = 8;
  OnDead on_dead = OnDead::kReroute;
  // Session by default (2026-11-25): the prefix key changes on every turn of a multi-turn
  // conversation, so each turn landed on another copy, away from the KV it built.
  RouteKey route_key = RouteKey::kSession;
  int session_choices = 2;
  double session_ttl_s = 1800.0;
  size_t session_cap = 1000000;
  int group_size = 1; // load routing: ranks per lockstep group
  double health_interval_s = 2.0;
  double probe_timeout_s = 1.5;
  double connect_timeout_s = 5.0;
  double io_timeout_s = 1800.0; // a stream's first token can take minutes under load
  int http_threads = kNodeRouterHttpThreads; // each stream holds one server thread
  // Start-up gate: seconds after start before the router serves without the
  // copies still missing. Applies only with more than one upstream.
  double ready_deadline_s = kDefaultReadyDeadlineS;
  // The process id of each copy, in upstream order, when a launcher started
  // them (tnd-serve sets TND_NODE_ROUTER_COPY_PIDS). Empty: unknown, and only
  // the deadline bounds the wait for a copy that never comes up.
  std::vector<int> copy_pids;
  // Seat-based session placement (F2.2). Unset reads TND_ROUTER_SEATS /
  // TND_ROUTER_SEATS_VRAM_ONLY ("1" = on, absent = off); the router resolves
  // both once at construction. Only an A/B arm sets them; the launcher passes
  // nothing new by default.
  std::optional<bool> seats_enabled;
  std::optional<bool> seats_vram_only;
};

class NodeRouter {
public:
  explicit NodeRouter(NodeRouterConfig cfg);
  ~NodeRouter();
  NodeRouter(const NodeRouter &) = delete;
  NodeRouter &operator=(const NodeRouter &) = delete;

  // Bind (port 0 picks a free port); returns the bound port, or -1. The socket
  // takes SO_REUSEADDR only, so a port another process listens on fails.
  int bind();
  // "cannot bind <host>:<port>: <reason>" after a failed bind(); empty otherwise.
  const std::string &bind_error() const { return bind_error_; }
  // Serve on the bound socket until stop(). Starts the health monitor and the
  // `stats` thread. Returns at once, serving nothing, when stop() already ran.
  void serve();
  // Stops serving; safe to call from any thread, more than once, and before
  // serve() has started. It closes the listening socket, then shuts the socket
  // of every request still waiting on a copy (a stream, or a buffered answer),
  // so each of those requests ends within milliseconds instead of at the I/O
  // timeout. A request cut this way, or arriving after stop(), is answered 503.
  // It returns once serve() has returned, or after connect_timeout_s + 1 s when
  // a server thread is stuck in a socket call it cannot interrupt (a client
  // that sent half a request, or does not read its response); the caller's own
  // deadline covers that case (node_router_main.cpp, kStopDeadlineS).
  void stop();
  NodeRouterPolicy &policy() { return policy_; }

  // The identity-stage provider of ADMISSION (admission.h). The constructor
  // reads it from the plugin host (tnd_ph_admission); null is the builtin,
  // which admits every request, and then every route behaves as before. With a
  // provider, every route of the router's table (node_router.cpp kRouterRoutes)
  // asks it first, and a proxied request carries the client's end-to-end
  // headers to the copy, so the copy's own identity stage sees the same
  // credential. Tests may install one before serve(); never while serving.
  void set_identity_provider(const tnd_admission_v1 *p, void *ctx) {
    identity_ = p;
    identity_ctx_ = ctx;
  }

private:
  // Probes copy `i`'s /health and marks it UP or DOWN; a local socket error marks nothing.
  // `always` false (a forward's failed connect): a copy already DOWN is not probed again, and a
  // passing probe that started after `since` is reused instead of probing again.
  ProbeResult probe_copy(size_t i, std::chrono::steady_clock::time_point since, bool always);

  struct Impl;
  NodeRouterConfig cfg_;
  // Resolved once from cfg_ or the environment; the policy and the proxy read
  // these, never the environment.
  bool seats_enabled_ = false;
  bool seats_vram_only_ = false;
  NodeRouterPolicy policy_;
  std::unique_ptr<Impl> impl_;
  std::string bind_error_;
  const tnd_admission_v1 *identity_ = nullptr;
  void *identity_ctx_ = nullptr;
  // The router's own request ids for its identity calls on the inference
  // routes (admission.h: never 0 there). They are not the ids a copy uses.
  std::atomic<uint64_t> next_req_id_{0};
  std::atomic<bool> running_{false};
  // stop() ran. Set under life_mu_, so serve() either starts both threads before
  // stop() looks at them or does not start them at all.
  std::atomic<bool> stopping_{false};
  // serve() has committed to listen and has not yet returned from it.
  std::atomic<bool> listening_{false};
  // stop() has told the HTTP server to stop; the server must be told once.
  std::atomic<bool> server_stop_sent_{false};
  std::mutex life_mu_;
  std::thread monitor_;
  std::thread stats_;
};

// Parse "http://host:port" (scheme optional). Throws std::invalid_argument.
std::pair<std::string, int> parse_upstream(const std::string &url);

} // namespace distributed
} // namespace tnd
