// src/models/qwen4exp/serve/solo_view.hpp - the pure per-slot view of a card's solo session (K17a): the session a
// lone slot's solo window runs on, which is the card's template session carrying the slot's OWN per-sequence state.
// `make_card_view` mirrors `QfnRuntime::make_view` (serve/slots.cpp:157-169) for a slot taken from any card's
// `SlotCard::states` instead of card 0's `bslot_ss[0]`: GDN, QSA and PLE-history POINTERS and the host-side PLE
// values come from the slot, everything else (the scratch, `k`, the arena pointers) from the template.
// `view_ple_in` / `view_ple_out` move the host-side PLE window (`ple_prev[2]`, `ple_token`) between a view and its
// slot around a solo window: the batch path advances the slot's copy (`commit_slots_begin`), the solo commit
// advances the bound session's (verify/commit.cpp:198-202), and only one of them can be right per window.
// Pure and host-only: every field it touches is a pointer or an int, so its CPU test needs no device.
#pragma once

#include "basalt/models/qwen4exp/decode/session.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// `view` = the card's template `tmpl` carrying the slot's own sequence state, exactly as `make_view` builds
/// card 0's views.  After the copy the view's `ple.token`/`ple.prev` point at the VIEW's own fields, so a solo
/// window commits into the view, not into the template or the slot (the view is never bound twice).
inline void make_card_view(const basalt::core::SessionState& tmpl, const basalt::core::SessionState& slot,
                           basalt::core::SessionState& view) {
    view = tmpl;
    view.gdn_state = slot.gdn_state;
    view.qsa_states = slot.qsa_states;
    view.ple_hist = slot.ple_hist;
    view.ple.hist = slot.ple_hist;
    view.ple_prev[0] = slot.ple_prev[0];
    view.ple_prev[1] = slot.ple_prev[1];
    view.ple_token = slot.ple_token;
    view.ple.token = &view.ple_token;
    view.ple.prev = view.ple_prev;
}

/// Before a solo window on `view`: take the PLE window the batch path advanced in the slot.
inline void view_ple_in(basalt::core::SessionState& view, const basalt::core::SessionState& slot) {
    view.ple_prev[0] = slot.ple_prev[0];
    view.ple_prev[1] = slot.ple_prev[1];
    view.ple_token = slot.ple_token;
}

/// After a solo window on `view`: hand the PLE window the solo commit advanced back to the slot, whose copy every
/// later batch window, draft and `make_view` reads.
inline void view_ple_out(const basalt::core::SessionState& view, basalt::core::SessionState& slot) {
    slot.ple_prev[0] = view.ple_prev[0];
    slot.ple_prev[1] = view.ple_prev[1];
    slot.ple_token = view.ple_token;
}

}  // namespace basalt::models::qwen4exp::serve
