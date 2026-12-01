// tests/models/qwen4exp/serve/solo_view_test.cpp - the pure card view of a solo slot (solo_view.hpp, K17a):
// make_card_view takes the GDN, QSA and PLE-history POINTERS and the host PLE window (ple_prev[2], ple_token) from
// the slot and EVERYTHING ELSE from the card's template session (the scratch, `k`, the arena pointers, the view's
// own ple_prev address), and repoints the view's ple.token/ple.prev at the view's own fields; the template and the
// slot come out untouched.  view_ple_in / view_ple_out move ple_prev[2] and ple_token in each direction only, and
// the round-trip slot -> view -> slot -> view is the identity on those three.  Host-only SessionStates with fake
// pointers; nothing is ever dereferenced.  K17f adds the pool solo summary's two averages (solo_batch_ms,
// qfn_state.hpp next to BatchTimes): the per-window run ms over the solo windows and over the batch ones, each 0
// when its window count is 0.
#include "models/qwen4exp/serve/solo_view.hpp"
#include "models/qwen4exp/serve/qfn_state.hpp"

#include <cstdint>
#include <cstdio>

using basalt::core::SessionState;
using basalt::models::qwen4exp::serve::BatchTimes;
using basalt::models::qwen4exp::serve::make_card_view;
using basalt::models::qwen4exp::serve::solo_batch_ms;
using basalt::models::qwen4exp::serve::view_ple_in;
using basalt::models::qwen4exp::serve::view_ple_out;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// distinct fake device addresses; nothing reads through them
float gdn_tmpl[1], gdn_slot[1], hist_tmpl[1], hist_slot[1];
float* R_tmpl;   // the template's residual scratch, an otherwise-plain field

SessionState make_tmpl() {
    SessionState t;
    t.max_cells = 4096;
    t.gdn_state = gdn_tmpl;
    t.qsa_states = reinterpret_cast<basalt::core::QsaState*>(0x1000);
    t.ple_hist = hist_tmpl;
    t.R = R_tmpl;
    t.k = 7;
    t.ple_prev[0] = -5;
    t.ple_prev[1] = -6;
    t.ple_token = -7;
    t.ple.token = &t.ple_token;
    t.ple.prev = t.ple_prev;
    t.ple.hist = t.ple_hist;
    return t;
}

SessionState make_slot() {
    SessionState s;
    s.gdn_state = gdn_slot;
    s.qsa_states = reinterpret_cast<basalt::core::QsaState*>(0x2000);
    s.ple_hist = hist_slot;
    s.ple_prev[0] = 10;
    s.ple_prev[1] = 20;
    s.ple_token = 30;
    s.ple.token = &s.ple_token;
    s.ple.prev = s.ple_prev;
    s.ple.hist = s.ple_hist;
    return s;
}
}  // namespace

int main() {
    // make_card_view: the slot's sequence state, the template's scratch
    const SessionState tmpl = make_tmpl();
    const SessionState slot = make_slot();
    SessionState v;
    make_card_view(tmpl, slot, v);
    check(v.gdn_state == gdn_slot, "make_card_view: gdn_state from the slot");
    check(v.qsa_states == slot.qsa_states, "make_card_view: qsa_states from the slot");
    check(v.ple_hist == hist_slot, "make_card_view: ple_hist from the slot");
    check(v.ple.hist == hist_slot, "make_card_view: ple.hist is the slot's ple_hist");
    check(v.ple_prev[0] == 10 && v.ple_prev[1] == 20, "make_card_view: ple_prev by value from the slot");
    check(v.ple_token == 30, "make_card_view: ple_token by value from the slot");
    check(v.ple.token == &v.ple_token, "make_card_view: ple.token points at the VIEW's ple_token");
    check(v.ple.prev == v.ple_prev, "make_card_view: ple.prev points at the VIEW's ple_prev");
    check(v.k == 7, "make_card_view: k from the template");
    check(v.R == R_tmpl, "make_card_view: the scratch (R) from the template");
    check(v.max_cells == 4096, "make_card_view: max_cells from the template");
    check(tmpl.ple_prev[0] == -5 && tmpl.ple_prev[1] == -6 && tmpl.ple_token == -7 && tmpl.gdn_state == gdn_tmpl &&
              tmpl.ple.token == &tmpl.ple_token,
          "make_card_view leaves the template alone");
    check(slot.ple_prev[0] == 10 && slot.ple_prev[1] == 20 && slot.ple_token == 30 && slot.gdn_state == gdn_slot &&
              slot.ple.token == &slot.ple_token,
          "make_card_view leaves the slot alone");

    // view_ple_in: the slot's window lands in the view, and nothing else moves
    SessionState w = tmpl;
    SessionState s2 = slot;
    s2.ple_prev[0] = 100;
    s2.ple_prev[1] = 200;
    s2.ple_token = 300;
    const float* gdn_before = w.gdn_state;
    const int64_t cells_before = w.max_cells;
    view_ple_in(w, s2);
    check(w.ple_prev[0] == 100 && w.ple_prev[1] == 200 && w.ple_token == 300, "view_ple_in moves ple_prev[2] and ple_token");
    check(w.gdn_state == gdn_before && w.max_cells == cells_before, "view_ple_in touches nothing else");

    // out, then back in from another view: the round-trip is the identity on the three fields
    SessionState s3;
    view_ple_out(w, s3);
    check(s3.ple_prev[0] == 100 && s3.ple_prev[1] == 200 && s3.ple_token == 300, "view_ple_out moves ple_prev[2] and ple_token");
    SessionState s4;
    s4.gdn_state = gdn_slot;   // the round-trip must not smuggle anything else either
    view_ple_out(w, s4);
    check(s4.gdn_state == gdn_slot, "view_ple_out touches nothing else");
    SessionState u = tmpl;
    view_ple_in(u, s3);
    check(u.ple_prev[0] == 100 && u.ple_prev[1] == 200 && u.ple_token == 300 && u.k == tmpl.k,
          "slot -> view -> slot -> view round-trips ple_prev[2] and ple_token");

    // solo_batch_ms (K17f): the pool solo summary's two run averages, from the batch counters
    double solo_ms = 0, batch_ms = 0;
    const BatchTimes zero;
    solo_batch_ms(zero, solo_ms, batch_ms);
    check(solo_ms == 0.0 && batch_ms == 0.0, "solo_batch_ms: zero windows -> 0 / 0");
    BatchTimes all_solo;
    all_solo.bt_windows = 5;
    all_solo.bt_solo = 5;
    all_solo.bt_solo_run = 12.5;
    all_solo.bt_run = 12.5;
    solo_batch_ms(all_solo, solo_ms, batch_ms);
    check(solo_ms == 2.5 && batch_ms == 0.0, "solo_batch_ms: all solo -> batch 0, solo run 12.5/5 = 2.5");
    BatchTimes mixed;
    mixed.bt_windows = 8;
    mixed.bt_solo = 4;
    mixed.bt_solo_run = 14.0;
    mixed.bt_run = 22.0;   // its 4 batch windows ran 8.0 ms all together
    solo_batch_ms(mixed, solo_ms, batch_ms);
    check(solo_ms == 3.5 && batch_ms == 2.0, "solo_batch_ms: mixed -> solo 14/4 = 3.5, batch (22-14)/4 = 2.0");

    std::printf("%s: %d\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
