// One log tag per part of the serve loop and of the scheduler's policy, so one `grep` follows one
// part through a server log (`server_tnd.log`).
//
// A tagged line is `<tag> [tnd] <the text the line had before>`. The `[tnd]` and the text stay, so
// a parser or a run-kit check that matches the old text still matches, and a check for the absence
// of `[tnd] FATAL` still means what it meant. The tag only adds a prefix.
//
// The scheduler (`csrc/core/scheduler_core.cpp`) prints nothing itself. The serve loop reads its
// policy switches and reports its events, so the scheduler's lines are printed in
// `csrc/server/serve_loop.cpp` under the TND-SCHED-* tags.
//
// Each macro is a string literal ending in one space, written in front of the format string:
//   std::fprintf(stderr, TND_TAG_SCHED_PREEMPT "[tnd] PREEMPT: %d request(s) ...\n", n);
//
// The MTP path has six tags; four are printed from Python only (`MTP_TAGS` in
// `python/tnd/serve.py`). Their table is in docs/speculative/IMPLEMENTATION.md.
#ifndef TND_SERVER_LOG_TAGS_H
#define TND_SERVER_LOG_TAGS_H

// ---- the serve loop --------------------------------------------------------------------------
// Which loop runs the steps and how a step is shaped: async or sync, early collect, the
// phase-decoupled and atomic prefill modes, the cold-burst decode hold, the shutdown drain.
#define TND_TAG_SERVE_LOOP "[TND-SERVE-LOOP] "
// How a prompt is cut and paced: chunked prefill, the chunk buckets, the prefill ITL target, the
// prefill admission cap, the step-time model that prices a chunk.
#define TND_TAG_SERVE_PREFILL "[TND-SERVE-PREFILL] "
// One request's fate before it runs: rejected for its length, or timed out in the queue; the queue
// cap; whether structured output can constrain a request.
#define TND_TAG_SERVE_REQUEST "[TND-SERVE-REQUEST] "
// The server stops: a forward crossing or a rendezvous failed and every request is failed.
#define TND_TAG_SERVE_FATAL "[TND-SERVE-FATAL] "
// The serve loop under expert parallelism (the EP convoy): the rendezvous mode at start, pad rows,
// the convoy's prefill cap, aligned admission, the lockstep route's price, a rank leaving.
// The convoy coordinator's own per-step lines keep their tags ([TND-CONVOY-STEP], -FORCEPAD, -ALIGN).
#define TND_TAG_SERVE_CONVOY "[TND-SERVE-CONVOY] "

// ---- the scheduler's policy and events ---------------------------------------------------------
// Who is admitted: LPM cache-aware order, its age term and hold, the KV fit cap, the stay set and
// its rotation bound, fair admission.
#define TND_TAG_SCHED_ADMIT "[TND-SCHED-ADMIT] "
// Where KV lives and what is evicted: the eviction policy, window planes, the host tier and its
// gate, demand above the pool, a stay-set rotation that took a cached conversation's room.
#define TND_TAG_SCHED_KV "[TND-SCHED-KV] "
// Running requests that lost their blocks this step.
#define TND_TAG_SCHED_PREEMPT "[TND-SCHED-PREEMPT] "

// ---- MTP (speculative decoding), the part printed from C++ ------------------------------------
// Which serve loop runs the verify rows. Same text as `MTP_TAG_LOOP` in python/tnd/serve.py.
#define TND_TAG_MTP_LOOP "[TND-MTP-LOOP] "
// Which requests draft: a request admitted with K = 0 on a drafting server, and why.
// Same text as `MTP_TAG_ADMIT` in python/tnd/serve.py.
#define TND_TAG_MTP_ADMIT "[TND-MTP-ADMIT] "

#endif  // TND_SERVER_LOG_TAGS_H
