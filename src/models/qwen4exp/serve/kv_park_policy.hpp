// src/models/qwen4exp/serve/kv_park_policy.hpp - what one kv_fit call does about a shortfall that only parking an
// idle conversation's K/V could cover.  Pure: serve/kv.cpp turns kv_fit's two park options into this and takes its
// two park branches from it, so the one option that forbids parking - the pre-grow ahead of a prompt read
// (serve/qfn_restore.cpp) - skips both, and nothing else has to be re-reasoned about.
#pragma once

namespace basalt::models::qwen4exp::serve {

/// Where a fit whose cells a park would cover sends the park.
/// `Here`: park them here, on this thread (a command-thread fit: make_room, the decode step's grow, a slot copy).
/// `Ask`: ask the command thread for the park and refuse the grow without stopping the slot (card 0's round worker,
/// `may_park` false: the conversation state a park reads is the command thread's to read, not the worker's).
/// `None`: neither - the fit goes on as if the park had given nothing, to its `min_cells` partial fit and then to the
/// floor refusal (`kv_short`).  The pre-grow's option: the cells it buys are an estimate of a read that has not
/// started, and parking is the one refusal that costs somebody else their K/V - the idle conversation parked for a
/// guess is the one that may be the next request.
enum class KvPark { Here, Ask, None };

/// kv_fit's two park options as one policy.  `no_park` wins over `may_park`, so a caller that does not pass it -
/// every caller that exists today - lands exactly on what `may_park` alone gave it: `Here` or `Ask`.
inline KvPark kv_park_policy(bool may_park, bool no_park) {
    return no_park ? KvPark::None : may_park ? KvPark::Here : KvPark::Ask;
}

/// Does a fit with this policy park at a shortfall - the one before the expert cache's shrink (idle conversations
/// whose time is up) and the one at the cache's floor (any idle one)?  `None` parks at neither, so its cells come
/// from free VRAM, the shrink, and the partial fit down to `min_cells` only - and with nothing parked it never
/// regrows the cache it parked into (kv.cpp's regrow runs only after a park gave cells).
inline bool kv_parks(KvPark p) { return p != KvPark::None; }

}  // namespace basalt::models::qwen4exp::serve
