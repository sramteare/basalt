// src/models/qwen4exp/serve/conversation.cpp - conversation operations for the persistent engine.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/protocol.hpp"
#include "qfn_state.hpp"
#include "solo_view.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/copy_stream.hpp"

#include <optional>

namespace basalt::models::qwen4exp::serve {

ConvStateSizes conv_state_sizes(const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss) {
    ConvStateSizes z;
    std::string error;
    // a split stage's session owns only its layer range's state (see SessionState's carve note); the geometry
    // and the carve have already passed engine validation
    basalt::core::conversation_session_sizes(g, ss, z, error);
    return z;
}

/// Copies the running state out (this session's carve only).  The caller has synchronized the device.
bool checkpoint_save(ConvCheckpoint& c, const basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g) {
    std::string error;
    if (basalt::core::conversation_checkpoint_save(c, ss, g, error)) return true;
    basalt::log::error("basalt serve", "checkpoint save: %s", error.c_str());   // the caller's ERR has no reason
    return false;
}

/// Puts a checkpoint's running state back; the positional cells below it are the caller's to guarantee.
bool checkpoint_restore(const ConvCheckpoint& c, basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g) {
    std::string error;
    if (basalt::core::conversation_checkpoint_restore(c, ss, g, error)) return true;
    basalt::log::error("basalt serve", "checkpoint restore: %s", error.c_str());
    return false;
}

/// The identity parked conversations on disk are written under (conversation_store.hpp): the model file
/// (its size and samples of its bytes) and the settings that change a state's bytes - the K/V type, the rope, the draft
/// layer, the image encoder, control vectors.  A file of another identity is never restored.
uint64_t conversation_identity(const Options& o, const basalt::core::ModelGeometry& g) {
    using basalt::core::conversation_store_hash;
    char num[512];
    std::snprintf(num, sizeof num, " rope %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g cvec %d %d %d %d", o.rope.scale,
                  o.rope.freq_base, o.rope.freq_scale, o.rope.orig_ctx, o.rope.ext_factor, o.rope.attn_factor,
                  o.rope.beta_fast, o.rope.beta_slow, o.cvec_first, o.cvec_last, o.cvec_mode, o.cvec_single);
    std::string text = std::string("basalt conversation state kv ") + o.kv + " rope " +
                       o.rope.type + num + " mtp " + o.mtp + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
    for (const auto& [path, scale] : o.cvec_files) text += " cvec " + path + " " + std::to_string(scale);
    uint64_t h = conversation_store_hash(text.data(), text.size(), 1);
    const int64_t geo[] = {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_v_heads, g.n_head_kv,
                           g.head_dim, g.idx_key_dim, g.n_expert, g.n_ff};
    h = conversation_store_hash(geo, sizeof geo, h);
    return basalt::core::conversation_store_hash_file(o.model, h);
}

// Save only on a switch/rewind, not on each continuing request. No graph
// addresses change: all parked images live in ordinary host vectors.
// `kept`: the tokens of the outgoing conversation the session goes on holding (the request continues from its
// own chain), 0 when another conversation takes the session
bool QfnRuntime::park_current(size_t held, int64_t kept) {
    ckd_finish();
    // the running request's card: its bookkeeping is the loaded one
    const ReadCard& rc = read_cards[(size_t) book_card];
    if ((!conversations->enabled() && !disk.enabled()) || !live_ok || live.empty()) return true;
    // below the token minimum: store nothing, evict nothing
    if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) {
        basalt::log::info("basalt serve", "conversation cache: %zu tokens below the minimum %d, not parked",
                          live.size(), o.conversation_cache_min_tokens);
        return true;
    }
    // the disk tier takes the image when there is no RAM tier or it cannot make room, unless the conversation is
    // short or stored already, or the request goes on from the chain's deepest checkpoint (the same
    // conversation's next turn: all it drops is the last reply)
    bool to_disk = !conversations->enabled();
    int64_t deepest = 0;
    for (const ConvCheckpoint& c : checks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
    const bool disk_wants = disk.enabled() && !(kept > 0 && kept >= deepest) &&
                            !disk_has(live, live_imgs, checks, cvec_cached);
    if (to_disk && !disk_wants) return true;
    // before make_room evicts oldest-first, the copies of this conversation a turn back go (they hold nothing
    // the outgoing chain does not, apart from the tail this conversation rewrote)
    if (const size_t dropped = conversations->drop_superseded(live, live_imgs, checks, cvec_cached))
        basalt::log::info("basalt serve", "conversation cache: dropped %zu superseded cop%s of this "
                     "conversation; parked=%zu", dropped, dropped == 1 ? "y" : "ies", conversations->size());
    // A layer split parks one image per stage: the first stage's (with the draft layer's K/V, the drafter
    // runs on CUDA0) and one per later stage (without it).  The checkpoints are moved apart into their
    // stage parts for the capture and put back together whichever way this ends (no running state copied).
    const size_t n_st = stages.size();
    const basalt::core::QsaState* draft0 = *rc.mtp_kv;
    auto draft_of = [&](size_t) -> const basalt::core::QsaState* { return nullptr; };
    basalt::core::ConversationCheckpointSplit cs;
    if (n_st > 0) cs = basalt::core::conversation_checkpoints_split(std::move(checks), n_st);
    struct MergeBack {
        basalt::core::ConversationCheckpointSplit& cs; std::vector<ConvCheckpoint>& checks; bool on;
        ~MergeBack() { if (on && !basalt::core::conversation_checkpoints_merge(std::move(cs), checks)) checks.clear(); }
    } merge_back{cs, checks, n_st > 0};
    const basalt::core::ConversationView view{live, live_imgs, n_st > 0 ? cs.stage0 : checks, cvec_cached};
    auto reuse = conversations->take_reuse(*rc.rsp);
    std::vector<basalt::core::ConversationKvReuse> stage_reuse = std::move(reuse.stages);
    stage_reuse.resize(n_st);
    reuse.stages.clear();
    // the later stages' estimates, each with its own retained K/V when it still fits
    size_t stage_estimate = 0, stage_retained = 0;
    for (size_t k = 0; k < n_st; ++k) {
        auto& st = stages[k];
        const basalt::core::OnDevice on(st->dev);
        const basalt::core::ConversationView view_k{live, live_imgs, cs.parts[k], cvec_cached};
        size_t b = 0;
        if (!basalt::core::conversation_snapshot_bytes(view_k, st->ss, g, draft_of(k), b, err)) {
            basalt::log::warn("basalt serve", "conversation cache: skip parking (stage CUDA%d: %s)",
                         st->dev, err.c_str());
            err.clear();
            return true;
        }
        if (!stage_reuse[k].kv.empty()) {
            size_t r = 0;
            if (basalt::core::conversation_snapshot_capture_bytes(stage_reuse[k], view_k, st->ss, g, draft_of(k),
                                                                  r, err)) {
                b = r;
                stage_retained += stage_reuse[k].bytes();
            } else {
                stage_reuse[k] = {};
                err.clear();
            }
        }
        stage_estimate += b;
    }
    size_t estimate = 0;
    if (!basalt::core::conversation_snapshot_bytes(view, **rc.rsp, g, draft0, estimate, err)) {
        basalt::log::warn("basalt serve", "conversation cache: skip parking (%s)", err.c_str());
        err.clear(); // A recoverable miss must not poison the batched draft prefill's error channel.
        return true;
    }
    const size_t fresh_estimate = estimate;
    if (!reuse.kv.empty() && !basalt::core::conversation_snapshot_capture_bytes(
            reuse, view, **rc.rsp, g, draft0, estimate, err)) {
        reuse = {};
        estimate = fresh_estimate;
        err.clear();
    }
    estimate += stage_estimate;
    // A park carrying its own retained K/V replaces memory the cache
    // already held, so capacity is make_room's call - it runs next either
    // way, and put()'s accounting still bounds the budget. The with-reuse
    // estimate must stay uncapped: it counts the retained buffers'
    // capacity and directories, and put() charges that same true size -
    // a capped figure would under-evict and overfill the budget.
    const bool ram_room = !to_disk && conversations->make_room(estimate, held);
    if (!to_disk && !ram_room && disk_wants) to_disk = true;   // larger than the RAM tier: the disk tier takes it
    if (to_disk ? disk.queued_bytes() + estimate > kDiskQueueCap : !ram_room) {
        basalt::log::info("basalt serve", "conversation cache: skip parking (snapshot %zu MiB exceeds available budget)",
                     estimate >> 20);
        return true;
    }
    const auto t0 = Clock::now();
    try {
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib * 1024 * 1024,
                                                  disk.enabled() ? disk_floor : 0);
        const size_t retained = reuse.bytes() + stage_retained;
        const size_t additional = estimate > retained ? estimate - retained : 0;
        if (basalt::core::Admission why; !capture_admit(additional, floor, &why)) {
            refuse_parking(why, "parking", live.size(), estimate);
            return true;
        }
        basalt::core::SavedConversation image;
        size_t reused_bytes = 0;
        // The capture in two phases, never nested (the copy_to_slot pattern): the card's drafter under the card's
        // lock on the legacy copy path, then rsp unlocked on this thread's own copy stream, which stops no round.
        basalt::core::ConversationKv draft_img;
        const basalt::core::OnDevice on0(rc.dev);   // rsp and the drafter are the card's
        if (draft0 != nullptr) {
            // (P1) the card's drafter - its working state, stores and ring - under the card's lock, no scope open.
            const basalt::program::serve::CardHold hold(*this, rc.card, "park_p1");
            if (!rc.mtp->snapshot_main(err)) return false;   // a streamed draft ring's own window
            // The sync_device equivalent, one wait short of it: the drafter's stream (the only writer of the
            // state saved below; a no-op when empty) and the legacy stream, neither of which stops a round.
            // The save copies synchronously (the legacy path: cudaMemcpy): its image is whole at the phase's end.
            if (!rc.mtp->idle(err)) return false;
            const cudaError_t le = cudaStreamSynchronize(cudaStreamLegacy);
            if (le != cudaSuccess) {
                err = std::string("park: the legacy stream failed: ") + cudaGetErrorString(le);
                return false;
            }
            // The draft layer's K/V with exactly the arguments conversation_snapshot_save used for it: *draft0
            // at the view's length, no indexer, one page short of the main prefix (the output cap can leave its
            // last cell uncomputed).  The reuse's draft entry travels with it: the whole reuse was validated
            // above, empty or the owned layers plus this one.
            const int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
            if (reuse.kv.size() == (size_t) std::max<int64_t>((*rc.rsp)->qsa_alloc, 0) + 1) {
                draft_img = std::move(reuse.kv.back());
                reuse.kv.pop_back();
            }
            if (!basalt::core::conversation_kv_save(draft_img, *draft0, g, (int64_t) view.ids.size(), false, err,
                                                    std::max<int64_t>(0, unchanged - 1), &reused_bytes)) return false;
        }   // the hold ends here: a round may run before P2 - it writes the drafter's working state, nothing P2 reads
        {
            // (P2) rsp, unlocked: the command thread's own session, and nothing advanced it since P1 (it owns
            // rsp): the draft image is of this conversation at the same position as the K/V saved here.
            if (!rsp_settled(rc, err)) return false;   // the one wait for everything that wrote rsp
            const cudaStream_t cs = basalt::core::thread_copy_stream();
            const basalt::core::ConversationCopyStream cscope(cs);
            if (!basalt::core::conversation_snapshot_save(image, view, **rc.rsp, g, nullptr, err,
                    std::move(reuse), &reused_bytes)) return false;
            if (const cudaError_t ce = cudaStreamSynchronize(cs); ce != cudaSuccess) {   // the image's bytes landed
                err = std::string("park: the copy stream failed: ") + cudaGetErrorString(ce);
                return false;
            }
            if (draft0 != nullptr) {   // the draft entry last, as in the one-save image
                image.kv.reserve(image.kv.size() + 1);   // its capacity too: image.bytes() counts the directory
                image.kv.push_back(std::move(draft_img));
            }
        }   // the scope closes before the stages loop: each later stage switches device, which a scope forbids
        for (size_t k = 0; k < n_st; ++k) {   // the later stages
            auto& st = stages[k];
            const basalt::core::OnDevice on(st->dev);
            if (const cudaError_t ce = cudaDeviceSynchronize(); ce != cudaSuccess) {
                err = std::string("stage sync failed: ") + cudaGetErrorString(ce);
                return false;
            }
            const basalt::core::ConversationView view_k{live, live_imgs, cs.parts[k], cvec_cached};
            basalt::core::SavedConversation part;
            if (!basalt::core::conversation_snapshot_save(part, view_k, st->ss, g, draft_of(k), err,
                    std::move(stage_reuse[k]), &reused_bytes))
                return false;
            image.stage_images.push_back(std::move(part));
        }
        if (basalt::core::Admission why; !capture_admit(0, floor, &why)) {
            refuse_parking(why, "parking (after the capture)", live.size(), image.bytes());
            return true;
        }
        parking_admitted();
        const size_t snapshot_bytes = image.bytes();
        const bool stored = to_disk ? disk.put(std::move(image), kDiskQueueCap)
                                    : conversations->put(std::move(image), held);
        basalt::log::info("basalt serve", "conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu snapshot_bytes=%zu reused_kv_bytes=%zu%s",
                     stored ? "parked" : "skipped", live.size(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                     conversations->size(), conversations->bytes(), conversations->evictions(), snapshot_bytes, reused_bytes,
                     to_disk ? " (to disk)" : "");
        report_conversations();
        // what the RAM tier evicted to make room goes to the disk tier
        for (auto& s : conversations->take_spilled())
            if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) disk.put(std::move(s), kDiskQueueCap);
    } catch (const std::bad_alloc&) {
        // The active state has not been touched. Continue with normal
        // prompt processing rather than killing a serving process.
        basalt::log::warn("basalt serve", "conversation cache: allocation failed; skip parking");
    }
    return true;
}

bool QfnRuntime::gpu_sync_ok() {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) return true;
    ckpt_why = std::string(": the GPU stopped responding before it (") + cudaGetErrorString(e) +
               ") - a GPU hang";
    return false;
}

// a checkpoint of the state after `cur[0, L)`, taken for `source`; false only when the copy itself failed.  `parts`: the stages'
// states saved at L (a split's mid-prompt checkpoint); without, they are read now (everything is at L)
bool QfnRuntime::checkpoint_at(const ReadCard& rc, int64_t L, std::vector<ConvCheckpoint>* parts, bool defer,
                               ConvCheckpoint::Source source) {
    ckpt_why.clear();
    ckd_finish();
    if (o.prompt_cache <= 0 || L < 1) return true;
    if (touch_check(L, source)) return true;
    ConvCheckpoint c;
    c.source = source;
    c.ids.assign(cur.begin(), cur.begin() + L);
    c.imgs = imgs_below(req_imgs, L);
    if (parts != nullptr) {
        if (parts->size() != stages.size() + 1) return false;
        c.state_a = std::move((*parts)[0].state_a);
        c.state_b = std::move((*parts)[0].state_b);
        c.state_c = std::move((*parts)[0].state_c);
        c.state_d = std::move((*parts)[0].state_d);
        c.state_e = std::move((*parts)[0].state_e);
        for (size_t i = 1; i < parts->size(); ++i) c.stage_parts.push_back(std::move((*parts)[i]));
    } else {
        {   // the reading card current: this sync waits for its read, not device 0's
            const basalt::core::OnDevice on(rc.dev);
            if (!gpu_sync_ok()) return false;
        }
        std::string ce;
        if (defers_checkpoint(defer, stages.empty(), rc.ckd != nullptr)) {
            if (!basalt::core::conversation_checkpoint_save_deferred(*rc.ckd, c, **rc.rsp, g, ce)) {
                basalt::log::error("basalt serve", "checkpoint save: %s", ce.c_str());
                return false;
            }
        } else if (!checkpoint_save(c, **rc.rsp, g)) return false;
        for (auto& st : stages) {   // a layer split's later stages: their sessions' part
            const basalt::core::OnDevice on(st->dev);
            ConvCheckpoint part;
            part.ids = c.ids;
            if (!gpu_sync_ok() || !checkpoint_save(part, st->ss, g)) return false;
            c.stage_parts.push_back(std::move(part));
        }
    }
    keep_check(std::move(c));
    return true;
}

// The conversations the engine holds go to the disk tier when no stored copy reaches within kDiskStaleTokens of
// them: the RAM tier's (at exit), the solo session's and every idle slot's, each with its draft layer's K/V.  Between
// requests (no slot decoding) this bounds what a crash or a kill loses; a slot's draft K/V is copied into the main
// store for the capture, which every request refills from its own store first, so between requests that runs only
// when the solo session holds no conversation of its own there.  At most `limit` images; returns those queued.
size_t QfnRuntime::spill_to_disk(bool at_exit, size_t limit) {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    size_t written = 0;
    const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
    if (at_exit)
        while (conversations->size() > 0) {
            basalt::core::SavedConversation s = conversations->take(conversations->size() - 1);
            if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec) && disk.put(std::move(s), kDiskQueueCap))
                ++written;
        }
    auto spill = [&](const basalt::core::SessionState& s, const std::vector<int32_t>& ids,
                     const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
        const basalt::core::ConversationView view{ids, imgs, cks, cvec};
        size_t bytes = 0;
        std::string se;
        if (!basalt::core::conversation_snapshot_bytes(view, s, g, mtp_kv, bytes, se)) {
            basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", se.c_str());
            return;
        }
        if (at_exit) disk.flush();   // one image in RAM at a time
        if (!admit_parking(bytes, floor, "disk write", ids.size(), bytes)) return;
        try {
            const auto t0 = Clock::now();
            basalt::core::SavedConversation image;
            if ((mtp_kv != nullptr && !mtp.snapshot_main(se)) ||   // a streamed draft ring's own window
                !basalt::core::conversation_snapshot_save(image, view, s, g, mtp_kv, se)) {
                basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", se.c_str());
                return;
            }
            if (disk.put(std::move(image), kDiskQueueCap)) {
                ++written;
                if (!at_exit)
                    basalt::log::info("basalt serve", "conversation cache: %zu tokens to disk between requests "
                                      "(captured in %.0f ms)", ids.size(),
                                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        } catch (const std::bad_alloc&) {
            basalt::log::warn("basalt serve", "conversation cache: allocation failed; not written to disk");
        }
    };
    std::string se;
    if (mtp_on && !mtp.use_main(se)) se.clear();
    const bool slot0_cached = slot0_is_solo && !bs.empty() && bs[0].cached;
    const bool solo_holds = live_ok && !live.empty() && !slot0_cached;
    if (solo_holds && !disk_has(live, live_imgs, checks, cvec_cached)) spill(ss, live, live_imgs, checks, cvec_cached);
    if (solo_holds && !at_exit && batch_spec) return written;   // the main store holds its draft K/V
    for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
        BSlot& sl = bs[(size_t) b];
        // gpu-mode pool: a replica slot's conversation stays on its card: the capture, its draft store and the
        // views are card 0's
        if (slot_card(b) != 0 || !sl.cached || sl.active || sl.partial ||
            disk_has(sl.ids, sl.imgs, sl.checks, sl.cvec)) continue;
        if (batch_spec && !mtp.copy_store(b, mtp.main_store(), (int64_t) sl.ids.size(), se)) {
            se.clear();
            continue;
        }
        make_view(rviews[(size_t) b], b);
        spill(rviews[(size_t) b], sl.ids, sl.imgs, sl.checks, sl.cvec);
    }
    if (at_exit) disk.flush();
    return written;
}

namespace {
// the VRAM a session's own QSA layers' K/V maps (the drafter's arena aside)
uint64_t qsa_kv_mapped(const basalt::core::SessionState& u) {
    uint64_t b = 0;
    for (int64_t j = 0; u.qsa_states != nullptr && j < u.qsa_alloc; ++j)
        if (const basalt::core::KvArena* a = u.qsa_states[u.qsa_ord0 + j].kv_arena) b += a->mapped_bytes();
    return b;
}
}  // namespace

// The idle conversations whose KV may leave VRAM, the longest idle first (the busy clock when each went idle, and
// its batch slot, -1 for the solo session's): those whose time is up (kParkAfterBusy), or with `any` every one.
// Idle: a cached batch slot other than `park_keep`, or the solo session's conversation while no request works
// there, holding cells beyond the base; not session `s` (null: none is excluded).  EK10a: `card` (default 0):
// another card lists only its own slots, through that card's slot sessions (`slot_state`, whose cells pay only its
// own card's grows, kv.cpp's kv_fit_card1), never the solo `ss`, and ignores kParkAfterBusy: its cells come back
// only when a request on that card needs the room, never on an idle timer.  The caller holds that card's lock.
std::vector<std::pair<double, int>> QfnRuntime::idle_list(const basalt::core::SessionState* s, bool any, int card,
                                                          int skip) {
    std::vector<std::pair<double, int>> idle;
    if (kv_floor <= 0 || bs.empty()) return idle;
    const double now = busy_now();
    auto holds = [&](const basalt::core::SessionState& u, double since) {
        return (s == nullptr || u.qsa_states != s->qsa_states) &&
               (any || card != 0 || now - since >= kParkAfterBusy) &&
               basalt::core::session_kv_cells(u) > kv_floor;
    };
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (slot_card(b) == card && sl.cached && !sl.active && !sl.partial && b != park_keep && b != skip &&
            holds(card == 0 ? *bslot_ss[0][(size_t) b] : slot_state(b), sl.idle_busy))
            idle.emplace_back(sl.idle_busy, b);
    }
    if (card == 0) {   // the solo session's conversation is card 0's alone
        const bool solo = solo_out != nullptr ? solo_out->live_ok && !solo_out->live.empty()
                                              : !solo_busy && live_ok && !live.empty();
        if (solo && !(slot0_is_solo && (bs[0].cached || bs[0].active || park_keep == 0)) && holds(ss, solo_idle_busy))
            idle.emplace_back(solo_idle_busy, -1);
    }
    std::sort(idle.begin(), idle.end());
    return idle;
}

// The VRAM session `s` is `need` bytes short of comes first from the KV idle conversations hold (idle_list), each
// moved out whole by park_one.  Returns the bytes given back, -1 when cells could not be given back.  The device is
// idle.  EK10a: `card` (default 0) is the card whose free VRAM is short: its own slots are parked (idle_list),
// under that card's lock the caller holds; card 0 as ever.
int64_t QfnRuntime::park_idle(const basalt::core::SessionState* s, int64_t need, bool any, std::string& e, int card,
                              int skip) {
    if (Runtime::on_round_worker) {   // 6d8: a park from a round thread could save or unmap a session the command
                                      // thread is copying (it copies without card 0's lock): the command thread parks
        basalt::log::error("basalt serve", "park_idle ran on a card round thread: only the command thread parks");
        std::abort();
    }
    int64_t given = 0;
    for (const auto& idle : idle_list(s, any, card, skip)) {
        if (given >= need) break;
        const int b = idle.second;
        const basalt::core::SessionState& u =
            b < 0 ? ss : card != 0 ? slot_state(b) : *bslot_ss[0][(size_t) b];   // the listed card's own session
        const uint64_t had = qsa_kv_mapped(u);
        if (!park_one(b, e)) {
            if (!e.empty()) return -1;
            continue;
        }
        given += (int64_t) (had - qsa_kv_mapped(u));
    }
    return given;
}

// An idle engine (no request, no slot decoding): one idle conversation whose time is up leaves VRAM and the expert
// cache maps what it held, while the cache is below its full size.  False when none went (`e` set on a failure).
bool QfnRuntime::park_idle_engine(std::string& e) {
    if (!xcache.segmented() || xcache.mapped_bytes() >= xcache.full_bytes() || idle_list(nullptr, false).empty())
        return false;
    if (!kv_drain(e)) return false;
    const int64_t before = xcache.slots();
    if (park_idle(nullptr, 1, false, e) <= 0 || !cache_regrow(e)) return false;
    basalt::log::info("basalt serve", "idle: the expert cache %lld -> %lld slots", (long long) before,
                      (long long) xcache.slots());
    return true;
}

// gpu-mode pool (6d8): card 0's round worker refused a grow that only a park could fit and asked for one (kv_fit's
// may_park false set park_want): parking is the command thread's alone, because it copies into and out of sessions
// without card 0's lock (copy_to_slot, a parked or restored `rsp`/`ss`) and idle_list could pick exactly those.
// dispatch calls this between commands and between the worker-slice waits - never inside a copy - so no park can
// save or unmap a session it is using.  The worker's next prologue retries the grow, as after any wake-up.
void QfnRuntime::card0_park_service() {
    // EK10c (review F4): card 0's ask is served first, card 1's after - on every path out of here (the two holds
    // are taken in sequence, never nested, so it cannot deadlock either way)
    const bool loan_was_out = card0_loan_out.load();
    card0_loan_out = any_loan_out();   // F2: clears a stale flag left by an errored read, so a waiting slot's next prologue may shrink again
    if (loan_was_out && !card0_loan_out.load())
        workers[0].cv.notify_one();   // 6g: the read's loan is gone: the waiting slot retries now (a service below wakes it too)
    const int64_t need = park_want.load(std::memory_order_acquire);
    if (need <= 0) { card1_park_service(); return; }   // EK10c: card 0 had no ask: the replica cards are served on this path too
    const bool any = park_want_any.load(std::memory_order_relaxed);   // the asks' policy, the old park(any)'s `any`
    const int64_t asked_at = park_want_at.load(std::memory_order_relaxed);   // steady-clock ns, set with the ask
    const auto t0 = Clock::now();
    std::string e;
    int64_t given = 0;
    {
        const basalt::program::serve::CardHold hold(*this, 0, "park_service");
        given = park_idle(nullptr, need, any, e);
    }
    // the result, for the asking slots: a service past their park_ask_served mark that gave <= 0 ends their wait.
    // Ordering: the release bump of park_served and the release clear of park_want pair with the acquire loads in
    // ask_park - a slot that reads the bump, or reads park_want cleared, also sees this service's park_last_given -
    // and the acquire load of park_want above pairs with ask_park's release raise, the one that published
    // park_want_any and park_want_at with it.
    park_last_given.store(given, std::memory_order_relaxed);
    park_served.fetch_add(1, std::memory_order_release);
    park_want.store(0, std::memory_order_release);
    park_want_any.store(false, std::memory_order_relaxed);
    workers[0].cv.notify_one();   // as slot_admitted wakes a worker: the waiting slot's next prologue retries
    const auto t1 = Clock::now();
    basalt::log::info("basalt serve", "elastic KV: parked %lld MiB for card 0's worker in %.1f ms (it waited %.1f ms)",
                      (long long) (given > 0 ? given >> 20 : 0),
                      std::chrono::duration<double, std::milli>(t1 - t0).count(),
                      (double) (std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count() -
                                asked_at) / 1e6);
    if (!e.empty()) basalt::log::warn("basalt serve", "elastic KV: parking for card 0's worker: %s", e.c_str());
    card1_park_service();   // EK10c: card 0's service is done, its hold released: the replica cards' asks now (never nested)
}

// EK10b: the replica cards' own service, the mirror of the one above: a card's round worker refused a grow its
// card's free VRAM could not pay for and asked for a park (kv_fit_card1 raised the slot's park_need1 entry, EK10c:
// per slot): what the card's idle conversations give back comes under that card's lock (park_idle's `card` = c:
// only its slots are listed and parked, EK10a).  EK11: every replica card with a worker is served for its own
// slots' asks (c = 1 .. the card count, one at a time), not just card 1: two cards' asks never share a need, a
// lock, the published given/served or the wake-up.  Called from card0_park_service's END (EK10c, review F4: after
// card 0's own service on every path out of it, so a waiting card-0 slot no longer waits for a replica park -
// under EK10b it ran at the start and card 0's park latency was extended by card 1's, whatever its comment then
// claimed) - between commands and between the worker-slice waits, never inside a copy, never nested in card 0's
// hold or in another card's - so every existing call site serves the replica cards too without touching
// program/serve.  Card 0's park_* atomics are never touched here; its worker is woken by its own service only.
void QfnRuntime::card1_park_service() {
    // EK10c: the asks are per slot and owned by the workers: serve each card's max over its slots.  EK10c2: and the
    // service clears what it served (the CAS below, card 0's clear of park_want mirrored): without it, a second
    // service before the waiting slot's next fit retries parked MORE idle conversations for the same served ask.
    // Each entry keeps the value read here: an ask raised after the read survives the CAS, a slot still short
    // re-raises its own on every fit (kv.cpp stores short_b with every ask), and a wait that ends without a
    // service still clears its entry itself (kv.cpp's timeout and futile ends, batch.cpp's fit and stop,
    // qfn_state.hpp's slot_activating)
    for (int c = 1; c < card_count() && c < worker_count(); ++c) {
        if (!park_need1 || !card_on_worker(c)) continue;   // only a card whose worker runs its slots can ask
        int64_t need = 0;
        std::vector<std::pair<size_t, int64_t>> asked;   // (slot, value read): the > 0 entries this service serves
        for (size_t b = 0; b < bs.size(); ++b)
            if (slot_card((int) b) == c) {
                const int64_t seen = park_need1[b].load(std::memory_order_acquire);
                if (seen > 0) asked.emplace_back(b, seen);
                need = std::max(need, seen);
            }
        if (need <= 0) continue;
        const auto t0 = Clock::now();
        std::string e;
        int64_t given = 0;
        {
            const basalt::program::serve::CardHold hold(*this, c, "park_service1");
            given = park_idle(nullptr, need, true, e, c);   // any idle one of the card: its cells go only on demand
        }
        // the ordering is card 0's above, with the card's own atomics: the release bump of park_served_c[c] pairs
        // with kv_fit_card1's acquire load - a slot that reads the bump also sees this service's park_last_given_c
        // [c], and the one whose wait ends goes on to the real refusal (kv.cpp).  EK10c2: with the result published
        // the served asks go: every entry this service read is cleared only if the worker left it unchanged (the
        // acq_rel CAS loses to a re-raised ask and to a wait's own clear), so the next service parks only for asks
        // still outstanding
        park_last_given_c[(size_t) c].store(given, std::memory_order_relaxed);
        park_served_c[(size_t) c].fetch_add(1, std::memory_order_release);
        for (auto& [b, seen] : asked)
            park_need1[b].compare_exchange_strong(seen, 0, std::memory_order_acq_rel);
        workers[(size_t) c].cv.notify_one();   // as card 0's above: the waiting slot's next prologue retries
        const auto t1 = Clock::now();
        if (given != 0)   // EK10c4: the no-wait band re-raises an ask every round, so an empty service (given == 0) must not log "parked 0 MiB" every pass
            basalt::log::info("basalt serve", "elastic KV: parked %lld MiB for CUDA%d's worker in %.1f ms",
                              (long long) (given > 0 ? given >> 20 : 0), cards[(size_t) c].dev,
                              std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (!e.empty())
            basalt::log::warn("basalt serve", "elastic KV: parking for CUDA%d's worker: %s", cards[(size_t) c].dev,
                              e.c_str());
    }
}

// Idle conversation `b` (a batch slot; -1: the solo session's) out of VRAM, its K/V cells beyond the base back to the
// driver: into the RAM tier when the RAM a capture must leave admits it, else nothing is copied when the disk tier
// holds it.  False when it stays in VRAM (`e` empty) or its cells could not be given back (`e` set).
// EK10a: a slot on another card (park_idle's `card`): its session is slot_state(b) (`bslot_ss[0]` holds only card
// 0's local slots), it is captured through a view of its card's own session (make_card_view, as the pool solo views
// at pool_cards.cpp:98), its draft rows sit in its card's own drafter at store `b - first`, and the capture and the
// unmap run on that card's device - the caller holds that card's lock (park_idle's contract, as card 0's).
bool QfnRuntime::park_one(int b, std::string& e) {
    if (Runtime::on_round_worker) {   // as park_idle above: parking is the command thread's alone (6d8)
        basalt::log::error("basalt serve", "park_one ran on a card round thread: only the command thread parks");
        std::abort();
    }
    const auto t0 = Clock::now();
    const bool c1 = b >= 0 && slot_card(b) != 0;
    SlotCard* pc = c1 ? &card_of(b) : nullptr;
    basalt::core::SessionState& u = b < 0 ? ss : c1 ? slot_state(b) : *bslot_ss[0][(size_t) b];
    std::optional<basalt::core::OnDevice> on_c1;   // the other card's capture and unmap run on its device
    std::optional<basalt::core::SessionState> c1_view;
    if (c1) {
        on_c1.emplace(pc->dev);
        c1_view.emplace();
        make_card_view(*pc->home, u, *c1_view);
        // the slot's last commit settles before any capture or unmap below (EK10a2, as the copy_from_slot (1a)
        // waits): an async solo commit leaves lazy GDN layers pending, and every branch can unmap cells a commit
        // graph still uses
        if (!pc->ver->wait_commit(e)) return false;             // the slot's last window and its commit
        if (batch_spec && !pc->mtp->idle(e)) return false;      // the drafter's stream: save_store reads what it wrote
        const cudaError_t le = cudaStreamSynchronize(cudaStreamLegacy);
        if (le != cudaSuccess) {
            e = std::string("park: the legacy stream failed: ") + cudaGetErrorString(le);
            return false;
        }
    }
    std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : solo_out != nullptr ? solo_out->live : live;
    std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : solo_out != nullptr ? solo_out->live_imgs : live_imgs;
    std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : solo_out != nullptr ? solo_out->checks : checks;
    const bool cvec = b >= 0 ? bs[(size_t) b].cvec : solo_out != nullptr ? solo_out->cvec : cvec_cached;
    const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
    basalt::core::SessionState* cap = c1_view.has_value() ? &*c1_view : &u;   // a slot's state is captured through
    if (!c1 && &u != &ss) {                                          // its card's view of the solo session
        make_view(rviews[(size_t) b], b);
        cap = &rviews[(size_t) b];
    }
    const int store = b >= 0 ? (c1 ? b - pc->first : b) : solo_draft_in0 ? 0 : mtp.main_store();
    const basalt::core::QsaState* dkv = c1 ? (batch_spec ? &pc->mtp->kv_state() : nullptr) : mtp_kv;
    std::string se;
    const basalt::core::ConversationView view{ids, imgs, cks, cvec};
    size_t est = 0;
    if (!basalt::core::conversation_snapshot_bytes(view, *cap, g, dkv, est, se)) {
        basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
        return false;
    }
    size_t moved = 0;   // its checkpoints are in RAM already: they move into the image
    for (const ConvCheckpoint& c : cks) moved += c.bytes();
    // the RAM a capture leaves free: the conversation cache's, the disk tier's, and the reserve
    const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20,
                                     disk.enabled() ? disk_floor : 0, basalt::platform::ram_reserve()});
    // below the token minimum: cells go back, the conversation is kept in neither tier
    const bool keep = o.conversation_cache_min_tokens <= 0 ||
                      (int64_t) ids.size() >= o.conversation_cache_min_tokens;
    bool to_ram = keep && capture_admit(est > moved ? est - moved : 0, floor);
    const bool on_disk = keep && !to_ram && disk.enabled() && (int64_t) ids.size() >= disk_min_tokens() &&
                         disk_has(ids, imgs, cks, cvec);
    if (!to_ram && !on_disk && keep) {   // said once per idle stretch
        double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
        const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
        if (noted != since)
            basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                              "the %llu MiB floor", who.c_str(), (est - std::min(est, moved)) >> 20,
                              (unsigned long long) (floor >> 20));
        noted = since;
        return false;
    }
    size_t bytes = 0;
    if (to_ram) {
        try {
            basalt::core::SavedConversation image;
            const std::vector<ConvCheckpoint> none;
            const basalt::core::ConversationView bare{ids, imgs, none, cvec};
            auto save_draft = [&]() {   // the draft rows: card 0's drafter, or the slot card's own (EK10a)
                if (c1)
                    return dkv == nullptr ||
                           pc->mtp->save_store(store, (int64_t) ids.size(), image.kv.emplace_back(), se);
                return mtp_kv == nullptr ||
                       mtp.save_store(store, (int64_t) ids.size(), image.kv.emplace_back(), se);
            };
            if (!basalt::core::conversation_snapshot_save(image, bare, *cap, g,
                    static_cast<const basalt::core::QsaState*>(nullptr), se) || !save_draft()) {
                basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
                return false;
            }
            if (!basalt::core::conversation_memory_admit(basalt::core::conversation_available_memory(), 0, floor)) {
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: RAM below the %llu MiB floor "
                                  "after its capture", who.c_str(), (unsigned long long) (floor >> 20));
                return false;
            }
            image.checkpoints = std::move(cks);
            bytes = image.bytes();
            conversations->put_slot(std::move(image), bs.size());
            for (auto& sc : conversations->take_spilled())
                if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), kDiskQueueCap);
        } catch (const std::bad_alloc&) {
            basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM: allocation failed", who.c_str());
            return false;
        }
    }
    const int64_t tokens = (int64_t) ids.size(), had = basalt::core::session_kv_cells(u);
    if (b >= 0) bs[(size_t) b].cached = false;
    else if (solo_out != nullptr) solo_out->live_ok = false;
    else live_ok = false;
    ids.clear();
    imgs.clear();
    cks.clear();
    for (int64_t j = 0; j < u.qsa_alloc; ++j)
        if (basalt::core::KvArena* a = u.qsa_states[u.qsa_ord0 + j].kv_arena)
            if (!a->unmap(kv_floor, e)) { e = "elastic KV: " + e; return false; }
    if (!c1) ++kv_moves;   // kv_moves stays card 0's counter (kv.cpp): a card-1 park runs here without its lock
    char where[64];
    if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB)", (double) bytes / 1048576.0);
    else if (on_disk) std::snprintf(where, sizeof where, "kept on disk only");
    else std::snprintf(where, sizeof where, "dropped, below the %d token minimum", o.conversation_cache_min_tokens);
    basalt::log::info("basalt serve", "%s's idle conversation, %lld tokens, %s in %.0f ms: %lld KV cells back",
                      who.c_str(), (long long) tokens, where,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                      (long long) (had - basalt::core::session_kv_cells(u)));
    return true;
}

void QfnRuntime::install_read_hooks(ReadCard* rc) {
    // live progress inside a chunk: PL <estimated position> <prompt tokens> <ms> <tokens/s>, at most twice a second
    rc->sp->on_layer = [this, last_ms = 0.0](int64_t layers_done, int64_t n_layers, int64_t T, int64_t p0) mutable {
        if (pp_total <= 0 || layers_done <= 0 || n_layers <= 0) return;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
        if (ms - last_ms < 500.0 && ms >= last_ms) return;
        last_ms = ms;
        const int64_t at = p0 + T * layers_done / n_layers;
        basalt::protocol::emit("PL %lld %lld %.0f %.1f\n", (long long) at, (long long) pp_total, ms,
                               ms > 0.0 ? 1000.0 * (double) (at - pp_from) / ms : 0.0);
    };
    rc->sp->on_chunk = [this, rc](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
        std::vector<int32_t> nxt((size_t) T);
        for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) cur[(size_t) (p0 + t + 1)];
        if (mtp_on) {
            // batched through the prompt path when it can (one GPU: a layer split's drafter is on the last stage).
            // The hook shrinks the hold to a batch: draft_kv syncs and `wrote`-reports a batch before releasing the
            // card, and a round may run in between; taking the card back is the hook's own, with use_main's pages.
            std::optional<basalt::program::serve::CardHold> draft_lock;
            const auto batch_hold = [&](bool enter, std::string& he) -> bool {
                if (!enter) { draft_lock.reset(); return true; }
                draft_lock.emplace(*this, rc->card, "chunk_draft");
                return rc->mtp->use_main(he);
            };
            const bool batched = !multi_gpu && rc->sp->draft_kv(*rc->mtp, R_rows, nxt.data(), T, p0, e, batch_hold);
            if (batched) rc->mtp->draft_chunks++;
            if (!e.empty()) return false;
            if (!batched) {   // the drafter's own pass: one hold over all of it, as ever
                const basalt::program::serve::CardHold draft_hold(*this, rc->card, "chunk_draft");
                if (!rc->mtp->use_main(e) || !rc->mtp->prefill(R_rows, nxt.data(), T, p0, e)) return false;
            }
        } else if (!e.empty()) {
            return false;
        }
        // progress for the server window: PP <position reached> <prompt tokens> <ms> <fresh tokens/s>
        const int64_t done = p0 + T;
        pp_reached = done;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
        std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) pp_total, ms,
                    ms > 0.0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0);
        basalt::core::progress_at("reading the prompt (batched), done up to token", done);
        basalt::core::progress_beat();
        std::fflush(stdout);
        if (o.prompt_cache_every > 0 && done >= pp_next_check) {
            if (done == pp_part_ckpt && !multi_gpu) {
                pp_next_check = done + o.prompt_cache_every;
                return true;
            }
            // measured: a mid-read checkpoint late in the read makes card 0's next round take 46-57 ms instead of
            // 11-29, so an overlapped read leaves out this periodic mid-read checkpoint while a card 0 slot is
            // decoding beside this chunk (--exp beside_checkpoints=1 keeps them; the lock-free per-chunk re-check
            // of reads_beside_decoding() is the same one the read loops make, and a stale value only costs one
            // checkpoint either way). What still covers the read: its part's own checkpoint at its end
            // (qfn_prompt.cpp), or - when that end is not a part boundary and any were skipped - the one
            // checkpoint ov_post takes at the read's end in their place. Trade: a read that ends early (BYIELD
            // park, BSTOP, failure) gets no end checkpoint and keeps only what was taken before it stopped
            static const bool beside_ckpts = basalt::core::exp_flag("beside_checkpoints", 0) == 1;
            bool saved = false;
            if (multi_gpu) {   // the stages' parts, saved when each of them read this chunk
                std::vector<ConvCheckpoint> parts;
                {
                    basalt::core::LockGuard<basalt::core::Mutex> lk(part_mu);
                    auto it = part_at.find(done);
                    if (it != part_at.end()) parts = std::move(it->second);
                    part_at.erase(part_at.begin(), part_at.upper_bound(done));
                }
                bool complete = parts.size() == stages.size() + 1;
                for (const ConvCheckpoint& k : parts) complete = complete && !k.state_a.empty();
                // checkpoint_at reads and writes only command-thread conversation state and `rsp`, which no round
                // touches, so it needs no card lock (as `ov_post`).
                saved = !complete || checkpoint_at(*rc, done, &parts);   // an incomplete set: no checkpoint here
            } else if (!beside_ckpts && rc->ov_active->load(std::memory_order_relaxed) && read_beside(*rc)) {
                saved = true;   // skipped, not failed: the schedule below moves on as if it had been saved
                ++ov_ckpts_skipped;   // the command thread counts them; the read's end logs them (prompt_read.cpp)
            } else {
                saved = checkpoint_at(*rc, done);
            }
            if (!saved) { e = "saving a conversation checkpoint failed" + ckpt_why; return false; }
            pp_next_check = done + o.prompt_cache_every;
        }
        return true;
    };
}

int QfnRuntime::init_conversations() {
    live_ok = false;

    check_clock = 0;   // the checkpoints' LRU clock; creation and every use advance it

    // (the checkpoints' pooled blocks were reserved, their pages written, before the RAM copy)
    if (o.prompt_cache > 0 && !multi_gpu) {
        std::string ce;
        if (!ckd.reserve(basalt::core::conversation_checkpoint_bytes(ss, g), ce))
            basalt::log::warn("basalt serve", "deferred checkpoint copy off: %s", ce.c_str());
    }

    cvec_cached = true;   // the control vector's state the live session and the checkpoints were read with
    // the session the request path reads, parks and restores: the solo one, or (a --batch request for a slot other
    // than 0) a view of it carrying that slot's state, so the prompt is read in the slot itself
    // (one view per slot, each at a fixed address: the verifier keeps solo window graphs per view)
    rviews = std::vector<basalt::core::SessionState>((size_t) std::max(o.batch, 1));
    rsp = &ss;
    conversations.emplace(
        o.prompt_cache > 0 ? (size_t) o.conversation_cache_mib * 1024 * 1024 : 0,
        (size_t) o.conversation_cache_slots);

    disk_floor = 0;                              // the RAM a capture or a read leaves free (set below)

    if (o.conversation_cache_disk_mib > 0) {
        std::string de;
        const auto t0 = Clock::now();
        disk.set_row_cells(basalt::kernels::qsa_real_shapes().idx_block);
        if (o.prompt_cache <= 0 || !stages.empty()) {
            basalt::log::warn("basalt serve", "conversation cache on disk off: %s",
                              o.prompt_cache <= 0 ? "--prompt-cache 0" : "a layer split");
        } else if (!disk.open(o.conversation_cache_dir, conversation_identity(o, g),
                              (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
            basalt::log::warn("basalt serve", "conversation cache on disk off: %s", de.c_str());
        } else {
            conversations->set_spill(true);
            const auto st = disk.stats();
            basalt::log::info("basalt serve", "conversation cache on disk: %s, %zu conversations of this model "
                              "(%.2f GiB), budget %lld MiB, indexed in %.0f ms", o.conversation_cache_dir.c_str(),
                              st.files, (double) st.bytes / 1073741824.0, (long long) o.conversation_cache_disk_mib,
                              std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
    }

    pp_total = 0;
    pp_from = 0;
    pp_next_check = 0;
    // the end of the part being read when the part loop saves a checkpoint there (else -1): the periodic
    // checkpoint skips that cell, the loop's copy runs beside what follows
    pp_part_ckpt = -1;
    // the position the prompt pass has read up to (a chunk's or a window's end): what a request cancelled mid-read
    // reports as read, instead of the whole prompt
    pp_reached = 0;
    pp_t0 = Clock::now();

    part_next = std::vector<int64_t>(stages.size() + 1, INT64_MAX);

    install_read_hooks(&read_cards[0]);
    if (multi_gpu) {   // the batched prompt is reported by its last stage (the drafter's rows are there)
        stages.back()->sp.on_chunk = std::move(sp.on_chunk);
        sp.on_chunk = nullptr;
        for (size_t i = 0; i <= stages.size(); ++i) {
            basalt::prefill::Prefill& stage_sp = i == 0 ? sp : stages[i - 1]->sp;
            basalt::core::SessionState& stage_ss = i == 0 ? ss : stages[i - 1]->ss;
            stage_sp.on_stage_chunk = [&, i](int64_t done, std::string& e) -> bool {
                if (o.prompt_cache <= 0 || o.prompt_cache_every <= 0 || done < part_next[i]) return true;
                part_next[i] = done + o.prompt_cache_every;
                ConvCheckpoint part;   // this stage's state at `done` (its stream is synchronized)
                part.ids.assign(cur.begin(), cur.begin() + done);
                if (!checkpoint_save(part, stage_ss, g)) { e = "saving a checkpoint part failed"; return false; }
                basalt::core::LockGuard<basalt::core::Mutex> lk(part_mu);
                auto& v = part_at[done];
                v.resize(stages.size() + 1);
                v[i] = std::move(part);
                return true;
            };
        }
    }
    drive.d.plan = ver.plan_sink();
    drive.d.pcie_num = std::max(0, std::min(256, (int) (o.pcie_frac * 256.0 + 0.5)));
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
