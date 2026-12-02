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
#include <string>
#include <vector>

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

/// The sizes below are the field INVENTORY the comparison rests on: a struct that grows has a new pointer the
/// comparison must grow to cover, and a test that only hand-picks fields will not notice.  When one of these
/// fires, list the new fields in `view_template_ok` and the test's fill/move-table, and refresh the number.
// SessionState's assert subtracts the `kv_extra` vector: a debug STL's vector (MSVC _ITERATOR_DEBUG_LEVEL=2,
// libstdc++ _GLIBCXX_DEBUG) is larger, and the tripwire must not blame that for a real field change.
static_assert(sizeof(basalt::core::SessionState) - sizeof(std::vector<basalt::core::KvArena*>) == 1016,
              "SessionState changed: update view_template_ok (K17l)");
static_assert(sizeof(basalt::core::GdnBuffers) == 128, "GdnBuffers changed: update view_template_ok (K17l)");
static_assert(sizeof(basalt::core::QsaBuffers) == 144, "QsaBuffers changed: update view_template_ok (K17l)");
static_assert(sizeof(basalt::core::MoEBuffers) == 72, "MoEBuffers changed: update view_template_ok (K17l)");
static_assert(sizeof(basalt::core::BlockBuffers) == 96, "BlockBuffers changed: update view_template_ok (K17l)");
static_assert(sizeof(basalt::core::PleRun) == 424, "PleRun changed: update view_template_ok (K17l)");
static_assert(sizeof(basalt::kernels::PleWeights) == 88, "PleWeights changed: update view_template_ok (K17l)");

/// The view's OTHER pointers are `tmpl`'s, copied once at load: `make_card_view` carries them across, and the solo
/// path reads them through the view every window.  If `home` ever re-allocated one of them after the view was
/// captured, the view would silently run the window on freed memory - so `decode_lone` refuses the solo path when
/// this returns false, naming the first field that differs.  Every compared field is written only at load
/// (load/sessions.cpp, load/vision.cpp, decode/mtp/load.cpp); the command thread's prompt read on a home session
/// writes its DATA and the Prefill's own buffers, never these pointers.  Deliberately NOT compared: the slot's
/// three (`gdn_state`, `qsa_states`, `ple_hist` - `decode_lone` checks those against the SLOT), `ple.hist`
/// (= the slot's `ple_hist`), `ple.token`/`ple.prev` (they point INTO the view by design) and
/// `gdn.state`/`gdn.conv_state` (the verify/solo path never READS them - it derives each layer's GDN row from
/// `gdn_state` itself; only the token/capture paths re-point them, via `gdn_point_at`, and read them).
inline bool view_template_ok(const basalt::core::SessionState& view, const basalt::core::SessionState& home,
                             std::string& what) {
    auto eq = [&what](const char* name, const void* v, const void* h) {
        if (v == h) return true;
        what = name;
        return false;
    };
    const basalt::core::GdnBuffers& vg = view.gdn;
    const basalt::core::GdnBuffers& hg = home.gdn;
    if (!eq("gdn.x_q8k", vg.x_q8k, hg.x_q8k) || !eq("gdn.x_q8_0", vg.x_q8_0, hg.x_q8_0) ||
        !eq("gdn.x_bf16", vg.x_bf16, hg.x_bf16) || !eq("gdn.qkv", vg.qkv, hg.qkv) ||
        !eq("gdn.conv_out", vg.conv_out, hg.conv_out) || !eq("gdn.h", vg.h, hg.h) ||
        !eq("gdn.alpha", vg.alpha, hg.alpha) || !eq("gdn.beta", vg.beta, hg.beta) ||
        !eq("gdn.gate", vg.gate, hg.gate) || !eq("gdn.o", vg.o, hg.o) || !eq("gdn.z", vg.z, hg.z) ||
        !eq("gdn.y", vg.y, hg.y) || !eq("gdn.y_q8k", vg.y_q8k, hg.y_q8k) ||
        !eq("gdn.y_q8_0", vg.y_q8_0, hg.y_q8_0) || !eq("qsa_state_arena", view.qsa_state_arena, home.qsa_state_arena) ||
        !eq("qsa_buf_arena", view.qsa_buf_arena, home.qsa_buf_arena) ||
        !eq("moe_arena", view.moe_arena, home.moe_arena) ||
        !eq("block_arena", view.block_arena, home.block_arena) || !eq("R", view.R, home.R) ||
        !eq("db", view.db, home.db))
        return false;
    if (view.kv_extra.size() != home.kv_extra.size()) { what = "kv_extra"; return false; }
    for (size_t i = 0; i < view.kv_extra.size(); ++i)
        if (!eq("kv_extra", view.kv_extra[i], home.kv_extra[i])) return false;
    const basalt::core::QsaBuffers& vb = view.qsa_bufs;
    const basalt::core::QsaBuffers& hb = home.qsa_bufs;
    if (!eq("qsa_bufs.x_q8_0", vb.x_q8_0, hb.x_q8_0) || !eq("qsa_bufs.x_q8k", vb.x_q8k, hb.x_q8k) ||
        !eq("qsa_bufs.x_bf16", vb.x_bf16, hb.x_bf16) || !eq("qsa_bufs.q_full", vb.q_full, hb.q_full) ||
        !eq("qsa_bufs.qcur", vb.qcur, hb.qcur) || !eq("qsa_bufs.kcur", vb.kcur, hb.kcur) ||
        !eq("qsa_bufs.vcur", vb.vcur, hb.vcur) || !eq("qsa_bufs.idx_raw", vb.idx_raw, hb.idx_raw) ||
        !eq("qsa_bufs.q_idx", vb.q_idx, hb.q_idx) || !eq("qsa_bufs.cell_scores", vb.cell_scores, hb.cell_scores) ||
        !eq("qsa_bufs.ids", vb.ids, hb.ids) || !eq("qsa_bufs.k_scratch", vb.k_scratch, hb.k_scratch) ||
        !eq("qsa_bufs.v_scratch", vb.v_scratch, hb.v_scratch) || !eq("qsa_bufs.attn", vb.attn, hb.attn) ||
        !eq("qsa_bufs.attn16", vb.attn16, hb.attn16) || !eq("qsa_bufs.attn32", vb.attn32, hb.attn32) ||
        !eq("qsa_bufs.attn_q8k", vb.attn_q8k, hb.attn_q8k) ||
        !eq("qsa_bufs.attn_scratch", vb.attn_scratch, hb.attn_scratch))
        return false;
    const basalt::core::MoEBuffers& vm = view.moe;
    const basalt::core::MoEBuffers& hm = home.moe;
    if (!eq("moe.x_bf16", vm.x_bf16, hm.x_bf16) || !eq("moe.x_f16", vm.x_f16, hm.x_f16) ||
        !eq("moe.logits", vm.logits, hm.logits) || !eq("moe.ids", vm.ids, hm.ids) ||
        !eq("moe.weights", vm.weights, hm.weights) || !eq("moe.shared", vm.shared, hm.shared) ||
        !eq("moe.sh_scratch", vm.sh_scratch, hm.sh_scratch) || !eq("moe.x_q8_0", vm.x_q8_0, hm.x_q8_0) ||
        !eq("moe.x_q8k", vm.x_q8k, hm.x_q8k))
        return false;
    const basalt::core::BlockBuffers& vk = view.block;
    const basalt::core::BlockBuffers& hk = home.block;
    if (!eq("block.R", vk.R, hk.R) || !eq("block.mixed", vk.mixed, hk.mixed) ||
        !eq("block.block_out", vk.block_out, hk.block_out) || !eq("block.inject", vk.inject, hk.inject) ||
        !eq("block.inject2", vk.inject2, hk.inject2) || !eq("block.gr_rs", vk.gr_rs, hk.gr_rs) ||
        !eq("block.head_q8k", vk.head_q8k, hk.head_q8k) || !eq("block.gr.xn", vk.gr.xn, hk.gr.xn) ||
        !eq("block.gr.gated", vk.gr.gated, hk.gr.gated) || !eq("block.gr.lo", vk.gr.lo, hk.gr.lo) ||
        !eq("block.dump", vk.dump, hk.dump))
        return false;
    const basalt::core::PleRun& vp = view.ple;
    const basalt::core::PleRun& hp = home.ple;
    if (!eq("ple.table", vp.table, hp.table) || !eq("ple.emb_dev", vp.emb_dev, hp.emb_dev) ||
        !eq("ple.emb_host", vp.emb_host, hp.emb_host) || !eq("ple.scratch", vp.scratch, hp.scratch))
        return false;
    const basalt::kernels::PleWeights& vw = vp.w;
    const basalt::kernels::PleWeights& hw = hp.w;
    return eq("ple.w.key_codes", vw.key_codes, hw.key_codes) && eq("ple.w.key_scales", vw.key_scales, hw.key_scales) &&
           eq("ple.w.value_bf16", vw.value_bf16, hw.value_bf16) && eq("ple.w.norm_key", vw.norm_key, hw.norm_key) &&
           eq("ple.w.norm_query", vw.norm_query, hw.norm_query) && eq("ple.w.norm_conv", vw.norm_conv, hw.norm_conv) &&
           eq("ple.w.conv1d_f16", vw.conv1d_f16, hw.conv1d_f16) &&
           eq("ple.w.key_native_data", vw.key_native_data, hw.key_native_data) &&
           eq("ple.w.key_native_q8_1", vw.key_native_q8_1, hw.key_native_q8_1) &&
           eq("ple.w.key_bf16", vw.key_bf16, hw.key_bf16);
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
