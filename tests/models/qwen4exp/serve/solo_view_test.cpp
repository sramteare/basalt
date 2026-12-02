// tests/models/qwen4exp/serve/solo_view_test.cpp - the pure card view of a solo slot (solo_view.hpp, K17a):
// make_card_view takes the GDN, QSA and PLE-history POINTERS and the host PLE window (ple_prev[2], ple_token) from
// the slot and EVERYTHING ELSE from the card's template session (the scratch, `k`, the arena pointers, the view's
// own ple_prev address), and repoints the view's ple.token/ple.prev at the view's own fields; the template and the
// slot come out untouched.  view_ple_in / view_ple_out move ple_prev[2] and ple_token in each direction only, and
// the round-trip slot -> view -> slot -> view is the identity on those three.  Host-only SessionStates with fake
// pointers; nothing is ever dereferenced.  K17f adds the pool solo summary's two averages (solo_batch_ms,
// qfn_state.hpp next to BatchTimes): the per-window run ms over the solo windows and over the batch ones, each 0
// when its window count is 0.  K17l adds view_template_ok: every template-owned pointer must still match the home
// session, a moved one is named, and the slot's three plus the per-window PLE pointers and the per-call
// gdn.state/conv_state selectors are deliberately NOT compared; the template fills EVERY compared pointer with a
// DISTINCT fake address and a move-table moves each field in turn, so a missing or swapped comparison bites.
#include "models/qwen4exp/serve/solo_view.hpp"
#include "models/qwen4exp/serve/qfn_state.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

using basalt::core::SessionState;
using basalt::models::qwen4exp::serve::BatchTimes;
using basalt::models::qwen4exp::serve::make_card_view;
using basalt::models::qwen4exp::serve::solo_batch_ms;
using basalt::models::qwen4exp::serve::view_ple_in;
using basalt::models::qwen4exp::serve::view_ple_out;
using basalt::models::qwen4exp::serve::view_template_ok;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// distinct fake device addresses; nothing reads through them.  EVERY pointer field view_template_ok compares gets
// its own address (K17l step 4): with nulls everywhere "a fresh view matches" is null == null for most fields and
// a swapped pair in the helper (e.g. comparing gdn.x_q8k with gdn.x_q8_0) would still pass.
float gdn_tmpl[1], gdn_slot[1], hist_tmpl[1], hist_slot[1];
float* R_tmpl;   // the template's residual scratch, aliased by `block.R` as session_init leaves it
uintptr_t fake_next = 0x10000;
template <class T> T* fake() {
    T* p = reinterpret_cast<T*>(fake_next);
    fake_next += 0x100;
    return p;
}
template <class T> void set_fake(T& f) {
    f = reinterpret_cast<T>(fake_next);
    fake_next += 0x100;
}

// one entry per pointer field view_template_ok compares: `name` exactly as the helper reports it, `set` moves
// that ONE field in a home copy; the loop in main checks a moved field makes the helper false AND names it.
struct Move {
    const char* name;
    void (*set)(SessionState&);
};
template <class T> void move_ptr(T& f) { f = reinterpret_cast<T>(0xE000); }
const Move kMoves[] = {
    {"gdn.x_q8k", [](SessionState& h) { move_ptr(h.gdn.x_q8k); }},
    {"gdn.x_q8_0", [](SessionState& h) { move_ptr(h.gdn.x_q8_0); }},
    {"gdn.x_bf16", [](SessionState& h) { move_ptr(h.gdn.x_bf16); }},
    {"gdn.qkv", [](SessionState& h) { move_ptr(h.gdn.qkv); }},
    {"gdn.conv_out", [](SessionState& h) { move_ptr(h.gdn.conv_out); }},
    {"gdn.h", [](SessionState& h) { move_ptr(h.gdn.h); }},
    {"gdn.alpha", [](SessionState& h) { move_ptr(h.gdn.alpha); }},
    {"gdn.beta", [](SessionState& h) { move_ptr(h.gdn.beta); }},
    {"gdn.gate", [](SessionState& h) { move_ptr(h.gdn.gate); }},
    {"gdn.o", [](SessionState& h) { move_ptr(h.gdn.o); }},
    {"gdn.z", [](SessionState& h) { move_ptr(h.gdn.z); }},
    {"gdn.y", [](SessionState& h) { move_ptr(h.gdn.y); }},
    {"gdn.y_q8k", [](SessionState& h) { move_ptr(h.gdn.y_q8k); }},
    {"gdn.y_q8_0", [](SessionState& h) { move_ptr(h.gdn.y_q8_0); }},
    {"qsa_state_arena", [](SessionState& h) { move_ptr(h.qsa_state_arena); }},
    {"qsa_buf_arena", [](SessionState& h) { move_ptr(h.qsa_buf_arena); }},
    {"moe_arena", [](SessionState& h) { move_ptr(h.moe_arena); }},
    {"block_arena", [](SessionState& h) { move_ptr(h.block_arena); }},
    {"R", [](SessionState& h) { move_ptr(h.R); }},
    {"db", [](SessionState& h) { move_ptr(h.db); }},
    {"kv_extra", [](SessionState& h) { move_ptr(h.kv_extra[0]); }},
    {"qsa_bufs.x_q8_0", [](SessionState& h) { move_ptr(h.qsa_bufs.x_q8_0); }},
    {"qsa_bufs.x_q8k", [](SessionState& h) { move_ptr(h.qsa_bufs.x_q8k); }},
    {"qsa_bufs.x_bf16", [](SessionState& h) { move_ptr(h.qsa_bufs.x_bf16); }},
    {"qsa_bufs.q_full", [](SessionState& h) { move_ptr(h.qsa_bufs.q_full); }},
    {"qsa_bufs.qcur", [](SessionState& h) { move_ptr(h.qsa_bufs.qcur); }},
    {"qsa_bufs.kcur", [](SessionState& h) { move_ptr(h.qsa_bufs.kcur); }},
    {"qsa_bufs.vcur", [](SessionState& h) { move_ptr(h.qsa_bufs.vcur); }},
    {"qsa_bufs.idx_raw", [](SessionState& h) { move_ptr(h.qsa_bufs.idx_raw); }},
    {"qsa_bufs.q_idx", [](SessionState& h) { move_ptr(h.qsa_bufs.q_idx); }},
    {"qsa_bufs.cell_scores", [](SessionState& h) { move_ptr(h.qsa_bufs.cell_scores); }},
    {"qsa_bufs.ids", [](SessionState& h) { move_ptr(h.qsa_bufs.ids); }},
    {"qsa_bufs.k_scratch", [](SessionState& h) { move_ptr(h.qsa_bufs.k_scratch); }},
    {"qsa_bufs.v_scratch", [](SessionState& h) { move_ptr(h.qsa_bufs.v_scratch); }},
    {"qsa_bufs.attn", [](SessionState& h) { move_ptr(h.qsa_bufs.attn); }},
    {"qsa_bufs.attn16", [](SessionState& h) { move_ptr(h.qsa_bufs.attn16); }},
    {"qsa_bufs.attn32", [](SessionState& h) { move_ptr(h.qsa_bufs.attn32); }},
    {"qsa_bufs.attn_q8k", [](SessionState& h) { move_ptr(h.qsa_bufs.attn_q8k); }},
    {"qsa_bufs.attn_scratch", [](SessionState& h) { move_ptr(h.qsa_bufs.attn_scratch); }},
    {"moe.x_bf16", [](SessionState& h) { move_ptr(h.moe.x_bf16); }},
    {"moe.x_f16", [](SessionState& h) { move_ptr(h.moe.x_f16); }},
    {"moe.logits", [](SessionState& h) { move_ptr(h.moe.logits); }},
    {"moe.ids", [](SessionState& h) { move_ptr(h.moe.ids); }},
    {"moe.weights", [](SessionState& h) { move_ptr(h.moe.weights); }},
    {"moe.shared", [](SessionState& h) { move_ptr(h.moe.shared); }},
    {"moe.sh_scratch", [](SessionState& h) { move_ptr(h.moe.sh_scratch); }},
    {"moe.x_q8_0", [](SessionState& h) { move_ptr(h.moe.x_q8_0); }},
    {"moe.x_q8k", [](SessionState& h) { move_ptr(h.moe.x_q8k); }},
    {"block.R", [](SessionState& h) { move_ptr(h.block.R); }},
    {"block.mixed", [](SessionState& h) { move_ptr(h.block.mixed); }},
    {"block.block_out", [](SessionState& h) { move_ptr(h.block.block_out); }},
    {"block.inject", [](SessionState& h) { move_ptr(h.block.inject); }},
    {"block.inject2", [](SessionState& h) { move_ptr(h.block.inject2); }},
    {"block.gr_rs", [](SessionState& h) { move_ptr(h.block.gr_rs); }},
    {"block.head_q8k", [](SessionState& h) { move_ptr(h.block.head_q8k); }},
    {"block.gr.xn", [](SessionState& h) { move_ptr(h.block.gr.xn); }},
    {"block.gr.gated", [](SessionState& h) { move_ptr(h.block.gr.gated); }},
    {"block.gr.lo", [](SessionState& h) { move_ptr(h.block.gr.lo); }},
    {"block.dump", [](SessionState& h) { move_ptr(h.block.dump); }},
    {"ple.table", [](SessionState& h) { move_ptr(h.ple.table); }},
    {"ple.emb_dev", [](SessionState& h) { move_ptr(h.ple.emb_dev); }},
    {"ple.emb_host", [](SessionState& h) { move_ptr(h.ple.emb_host); }},
    {"ple.scratch", [](SessionState& h) { move_ptr(h.ple.scratch); }},
    {"ple.w.key_codes", [](SessionState& h) { move_ptr(h.ple.w.key_codes); }},
    {"ple.w.key_scales", [](SessionState& h) { move_ptr(h.ple.w.key_scales); }},
    {"ple.w.value_bf16", [](SessionState& h) { move_ptr(h.ple.w.value_bf16); }},
    {"ple.w.norm_key", [](SessionState& h) { move_ptr(h.ple.w.norm_key); }},
    {"ple.w.norm_query", [](SessionState& h) { move_ptr(h.ple.w.norm_query); }},
    {"ple.w.norm_conv", [](SessionState& h) { move_ptr(h.ple.w.norm_conv); }},
    {"ple.w.conv1d_f16", [](SessionState& h) { move_ptr(h.ple.w.conv1d_f16); }},
    {"ple.w.key_native_data", [](SessionState& h) { move_ptr(h.ple.w.key_native_data); }},
    {"ple.w.key_native_q8_1", [](SessionState& h) { move_ptr(h.ple.w.key_native_q8_1); }},
    {"ple.w.key_bf16", [](SessionState& h) { move_ptr(h.ple.w.key_bf16); }},
};

SessionState make_tmpl() {
    SessionState t;
    t.max_cells = 4096;
    t.gdn_state = gdn_tmpl;
    t.qsa_states = reinterpret_cast<basalt::core::QsaState*>(0x1000);
    t.ple_hist = hist_tmpl;
    R_tmpl = fake<float>();
    t.R = R_tmpl;
    t.k = 7;
    set_fake(t.db);
    set_fake(t.qsa_state_arena);
    set_fake(t.qsa_buf_arena);
    set_fake(t.moe_arena);
    set_fake(t.block_arena);
    t.kv_extra.push_back(fake<basalt::core::KvArena>());
    set_fake(t.gdn.x_q8k);
    set_fake(t.gdn.x_q8_0);
    set_fake(t.gdn.x_bf16);
    set_fake(t.gdn.qkv);
    set_fake(t.gdn.conv_out);
    set_fake(t.gdn.h);
    set_fake(t.gdn.alpha);
    set_fake(t.gdn.beta);
    set_fake(t.gdn.gate);
    set_fake(t.gdn.o);
    set_fake(t.gdn.z);
    set_fake(t.gdn.y);
    set_fake(t.gdn.y_q8k);
    set_fake(t.gdn.y_q8_0);
    set_fake(t.qsa_bufs.x_q8_0);
    set_fake(t.qsa_bufs.x_q8k);
    set_fake(t.qsa_bufs.x_bf16);
    set_fake(t.qsa_bufs.q_full);
    set_fake(t.qsa_bufs.qcur);
    set_fake(t.qsa_bufs.kcur);
    set_fake(t.qsa_bufs.vcur);
    set_fake(t.qsa_bufs.idx_raw);
    set_fake(t.qsa_bufs.q_idx);
    set_fake(t.qsa_bufs.cell_scores);
    set_fake(t.qsa_bufs.ids);
    set_fake(t.qsa_bufs.k_scratch);
    set_fake(t.qsa_bufs.v_scratch);
    set_fake(t.qsa_bufs.attn);
    set_fake(t.qsa_bufs.attn16);
    set_fake(t.qsa_bufs.attn32);
    set_fake(t.qsa_bufs.attn_q8k);
    set_fake(t.qsa_bufs.attn_scratch);
    set_fake(t.moe.x_bf16);
    set_fake(t.moe.x_f16);
    set_fake(t.moe.logits);
    set_fake(t.moe.ids);
    set_fake(t.moe.weights);
    set_fake(t.moe.shared);
    set_fake(t.moe.sh_scratch);
    set_fake(t.moe.x_q8_0);
    set_fake(t.moe.x_q8k);
    t.block.R = R_tmpl;   // session_init: R aliases block.R
    set_fake(t.block.mixed);
    set_fake(t.block.block_out);
    set_fake(t.block.inject);
    set_fake(t.block.inject2);
    set_fake(t.block.gr_rs);
    set_fake(t.block.head_q8k);
    set_fake(t.block.gr.xn);
    set_fake(t.block.gr.gated);
    set_fake(t.block.gr.lo);
    set_fake(t.block.dump);
    set_fake(t.ple.table);
    set_fake(t.ple.emb_dev);
    set_fake(t.ple.emb_host);
    set_fake(t.ple.scratch);
    set_fake(t.ple.w.key_codes);
    set_fake(t.ple.w.key_scales);
    set_fake(t.ple.w.value_bf16);
    set_fake(t.ple.w.norm_key);
    set_fake(t.ple.w.norm_query);
    set_fake(t.ple.w.norm_conv);
    set_fake(t.ple.w.conv1d_f16);
    set_fake(t.ple.w.key_native_data);
    set_fake(t.ple.w.key_native_q8_1);
    set_fake(t.ple.w.key_bf16);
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

    // view_template_ok (K17l): the fresh view carries the template's pointers, so it matches its home session
    std::string what;
    check(view_template_ok(v, tmpl, what), "view_template_ok: a fresh view matches its template");
    // a template-owned pointer re-allocated in HOME after the capture is caught, and named: one case per compared
    // field (the distinct fake addresses make even a swapped pair in the helper fail), plus the grown vector
    for (const Move& m : kMoves) {
        SessionState hm = tmpl;
        m.set(hm);
        check(!view_template_ok(v, hm, what) && what == m.name,
              (std::string("view_template_ok: a moved ") + m.name + " is named").c_str());
    }
    SessionState home_moved = tmpl;
    home_moved.kv_extra.push_back(reinterpret_cast<basalt::core::KvArena*>(0x9400));
    check(!view_template_ok(v, home_moved, what) && what == "kv_extra", "view_template_ok: a grown kv_extra is named");
    // what it must NOT compare: the slot's three (decode_lone checks them against the SLOT), the PLE pointers
    // that point into the view itself, and the per-call gdn.state/conv_state selectors
    SessionState home_slot_fields = tmpl;
    home_slot_fields.gdn_state = reinterpret_cast<float*>(0x9500);
    home_slot_fields.qsa_states = reinterpret_cast<basalt::core::QsaState*>(0x9600);
    home_slot_fields.ple_hist = reinterpret_cast<float*>(0x9700);
    home_slot_fields.ple.hist = home_slot_fields.ple_hist;
    home_slot_fields.ple.token = &home_slot_fields.ple_token;
    home_slot_fields.ple.prev = home_slot_fields.ple_prev;
    home_slot_fields.gdn.state = reinterpret_cast<float*>(0x9800);
    home_slot_fields.gdn.conv_state = reinterpret_cast<float*>(0x9900);
    check(view_template_ok(v, home_slot_fields, what),
          "view_template_ok ignores the slot's fields, the per-window PLE pointers and gdn.state/conv_state");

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
