// src/program/serve/card_trace.hpp - the trace layout of the card worker locks and rounds: the three extension
// sites (trace.hpp kReserved..kCount) a card's lock waits, lock holds and rounds use, and the NVTX category base of
// the card round threads.  CardHold (state.hpp) is one user; a model's card round threads (e.g. the gpu-mode pool's
// card_loop, src/models/qwen4exp/serve/pool_cards.cpp) are the other.  They live here, in shared code beside
// CardHold, because the shared CardHold cannot include a model's header (qfn_state.hpp includes state.hpp, so the
// include would cycle) and "logic exists once" wants one definition of these ids for both.  name_card_sites() names
// the sites before any card worker starts (pool_cards.cpp card_start).
#pragma once

#include "basalt/core/trace.hpp"

namespace basalt::program::serve {

/// site 32: a thread waiting for a card's worker mutex - the round worker's own wait for it each round, and a
/// command-thread CardHold's give-way loop and its blocking lock (only when they really wait).  Payload: the card.
inline constexpr basalt::core::trace::Site card_lock_wait = (basalt::core::trace::Site) 32;
/// site 33: a command-thread CardHold holding a card's worker mutex, lock to unlock.  Payload: the card.  A Span,
/// not a Scope: other_card_holds destroys its holds first to last, so the hold ranges end out of nesting order.
/// Emplaced only while the rings are on (CardHold is hot: with the rings off a hold adds no NVTX call).
inline constexpr basalt::core::trace::Site card_lock_hold = (basalt::core::trace::Site) 33;
/// site 34: one card round on its worker thread (batch_round_part and its commit settle).  Payload: the slots in
/// the round.  A Scope: one worker thread, and the round nests inside nothing this thread opens.
inline constexpr basalt::core::trace::Site card_round = (basalt::core::trace::Site) 34;
/// card ci's NVTX category is kCardCategory0 + ci (trace categories: 1 is command; 2..15 are free for extensions,
/// bound with bind_category)
inline constexpr uint32_t kCardCategory0 = 3;

/// Name the three sites (name_site is first-wins, so calling this more than once is harmless).  card_start calls it
/// on the command thread before any card worker is started and can use the sites; any other code that uses them may
/// call it too.
inline void name_card_sites() {
    basalt::core::trace::name_site(card_lock_wait, "card_lock_wait");
    basalt::core::trace::name_site(card_lock_hold, "card_lock_hold");
    basalt::core::trace::name_site(card_round, "card_round");
}

}  // namespace basalt::program::serve
