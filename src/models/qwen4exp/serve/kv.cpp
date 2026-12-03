// src/models/qwen4exp/serve/kv.cpp - kv operations.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "kv_park_policy.hpp"
#include "qfn_state.hpp"
#include "kv_shrink_guard.hpp"

namespace basalt::models::qwen4exp::serve {

// the expert cache never shrinks below the slots the prompt path's smallest loan needs (a 256-token chunk, and
// the 128 slots a loan leaves), so the next prompt can always be read
int64_t QfnRuntime::cache_floor_slots() {
    if (pf_parts.empty() || pf_parts[0].first < 0) return 0;
    const int64_t k = part_slots(pf_parts[0], 256, basalt::prefill::Prefill::kRingFullDepth);
    int64_t f = k + 128;
    if (o.prefill_auto) f = std::max<int64_t>(f, (k * 100 + auto_lend_pct - 1) / auto_lend_pct);
    return std::min<int64_t>(f, xcache.full_slots());
}

// The elastic KV's ceiling: the cells all sessions can back together before the expert cache would go below its
// floor - what they back now, plus what the free VRAM above the reserve and the cache's tail down to the floor pay
// for (kv_fit's test; past it a request is refused).  -1 without an elastic KV.
int64_t QfnRuntime::kv_ceiling() {
    if (kv_floor <= 0) return -1;
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    int64_t spare = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20));
    if (xcache.segmented()) {
        const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        spare += gran * basalt::program::kv_cache_spare_granules(
                            xcache.mapped_bytes(), gran, cache_floor_slots(),
                            [&](int64_t keep) { return xcache.slots_after_shrink(keep); });
    }
    std::vector<basalt::core::SessionState*> sess = {&ss};
    for (size_t b = 0; !bslot_ss.empty() && b < bslot_ss[0].size(); ++b)
        if (bslot_ss[0][b].get() != &ss) sess.push_back(bslot_ss[0][b].get());
    std::vector<int64_t> backed, max_cells;
    for (const basalt::core::SessionState* s : sess) {
        backed.push_back(basalt::core::session_kv_cells(*s));
        max_cells.push_back(s->max_cells);
    }
    return basalt::program::kv_ceiling_cells(backed, max_cells, spare, [&](size_t i, int64_t cells) {
        return (int64_t) basalt::core::session_kv_grow_bytes(*sess[i], cells);
    });
}

// the server's copy of the ceiling, sent again whenever it moves
void QfnRuntime::kv_ceiling_note() {
    const int64_t n = kv_ceiling();
    if (n < 0 || n == kv_ceiling_sent) return;
    kv_ceiling_sent = n;
    std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
    std::fflush(stdout);
}

// The experts the decoding slots routed lately leave CUDA0's slots from `first` on, which a prompt's loan or the
// KV is about to take: each trades places with a less-routed expert of its layer below `first` that has a RAM
// copy (a slot keeps its layer's size; the experts from `first` on come back from RAM).  One blob copy per
// trade; the table is uploaded by the caller.  `why` names the taker for the log.  `lent_out`: entries whose
// slots a loan still out holds (the prompt path's buffers, no expert), so their experts are copied from RAM.
bool QfnRuntime::move_routed_below(int64_t first, const char* why, std::string& e,
                                const std::vector<serve_loans::LentEntry>* lent_out) {

    if (drive.d.usage.empty() || srcp != &src || !src.complement_ready() || multi_gpu || first <= 0 ||
        first >= xcache.slots())
        return true;
    const auto t0 = Clock::now();
    const auto& lay = basalt::kernels::cpu::expert_layout();
    int64_t moved = 0, routed = 0, from_ram = 0;
    std::vector<uint8_t> out_of;
    if (lent_out != nullptr && !lent_out->empty()) {
        out_of.assign(host_res.size(), 0);
        for (const auto& [i, slot] : *lent_out) out_of[(size_t) i] = 1;
    }
    std::vector<uint8_t> in_ram((size_t) g.n_expert);
    std::vector<serve_loans::RoutedTrade> trades;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const float* u = drive.d.usage.data() + (size_t) (l * g.n_expert);
        int32_t* r = host_res.data() + (size_t) (l * g.n_expert);
        for (int64_t ex = 0; ex < g.n_expert; ++ex) in_ram[(size_t) ex] = src.has_resident(l, ex) ? 1 : 0;
        trades.clear();
        routed += serve_loans::plan_routed_trades(u, r, in_ram.data(),
                                                  out_of.empty() ? nullptr : out_of.data() + (size_t) (l * g.n_expert),
                                                  (int32_t) g.n_expert, first, trades);
        for (const serve_loans::RoutedTrade& t : trades) {
            const void* from = xcache.device_slot(t.from);
            cudaMemcpyKind kind = cudaMemcpyDeviceToDevice;
            if (t.from_ram) {
                if ((from = srcp->blob(l, t.hot)) == nullptr) {
                    e = "moving an expert out of the cache's tail: its RAM copy is gone";
                    return false;
                }
                kind = cudaMemcpyHostToDevice;
                ++from_ram;
            }
            if (cudaMemcpyAsync(xcache.device_slot(t.to), from, (size_t) lay.blob_bytes(l), kind, adapt_stream) !=
                cudaSuccess) {
                e = std::string("moving an expert out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            r[t.hot] = t.to;
            r[t.cold] = t.from;
            ++moved;
        }
    }
    if (moved > 0 && cudaStreamSynchronize(adapt_stream) != cudaSuccess) {
        e = std::string("moving experts out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const std::string ram_note = from_ram > 0 ? std::to_string(from_ram) + " from RAM, " : std::string();
    basalt::log::info("basalt batch", "%s: %lld of the %lld routed experts in the cache's last %lld slots moved "
                         "below them (%s%.1f ms)", why, (long long) moved, (long long) routed,
                 (long long) (xcache.slots() - first), ram_note.c_str(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

bool QfnRuntime::kv_drain(std::string& e) {
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "elastic KV: an adaptive swap failed"; return false; }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "elastic KV: a prompt's loan is still out"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("elastic KV: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

// maps the cache's tail again as far as the free VRAM above the reserve allows, and refills the slots it gets
// back: each with the expert it held, or (when that one is resident again, or has no RAM copy any more) the
// layer's most-routed expert that no GPU holds and RAM does
bool QfnRuntime::cache_regrow(std::string& e) {
    if (!xcache.segmented() || xcache.mapped_bytes() >= xcache.full_bytes()) return true;
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const int64_t room = (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20);
    if (room <= 0) return true;
    std::string gerr;
    (void) xcache.grow(xcache.mapped_bytes() + room, gerr);   // what it could not map stays with the driver
    const int64_t live = xcache.slots();
    auto usable = [&](int64_t j) {
        const int64_t l = j / g.n_expert, ex = j % g.n_expert;
        return host_res[(size_t) j] < 0 && (!src.complement_ready() || src.has_resident(l, ex)) &&
               !(peer.valid() && peer.has(l, ex));
    };
    std::vector<std::pair<int32_t, int32_t>> keep_out;
    std::string ferr;
    for (const auto& [i, slot] : vram_evicted) {
        if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
        const int64_t layer = i / g.n_expert;
        int64_t pick = usable(i) ? i : -1;
        if (pick < 0) {
            float best = -1.0f;
            for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                const int64_t j = layer * g.n_expert + ex;
                if (!usable(j)) continue;
                const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) j];
                if (u > best) { best = u; pick = j; }
            }
        }
        if (pick < 0) continue;
        const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
        if (b == nullptr || !xcache.fill_slot_queued(slot, b, ferr,
                (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer))) {
            e = "elastic KV: refilling the cache failed: " + ferr;
            return false;
        }
        host_res[(size_t) pick] = slot;
    }
    vram_evicted.swap(keep_out);
    if (!xcache.sync_queued(ferr)) { e = "elastic KV: " + ferr; return false; }
    res_upload();
    relend();
    return true;
}

// The experts the KV just took CUDA0's slots from take the peer's slots of less-routed experts (by the routing counts,
// then the profile's rank), so the next most-routed experts stay on a GPU while the KV holds CUDA0's tail.  Between
// windows: the copies come from the RAM copy and land before it returns.
bool QfnRuntime::peer_take(const std::vector<int32_t>& off, std::string& e) {
    if (off.empty() || !peer.valid() || peer.exclusive() || peer.asleep() || !xpeers.empty()) return true;
    const auto t0 = Clock::now();
    auto used = [&](int32_t i) { return drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) i]; };
    auto rank = [&](int32_t i) { return prof_rank.empty() ? 0 : prof_rank[(size_t) i]; };
    auto better = [&](int32_t a, int32_t b) {
        const float ua = used(a), ub = used(b);
        return ua != ub ? ua > ub : rank(a) < rank(b);
    };
    peer.apply_pending(true);
    const std::vector<int32_t>& pres = peer.residency();
    // one pool when every layer's blobs are one size (a slot takes any layer's expert), else one per layer
    const int64_t pools = xq_across ? 1 : g.n_layers;
    auto pool_of = [&](size_t i) { return xq_across ? (size_t) 0 : i / (size_t) g.n_expert; };
    std::vector<std::vector<int32_t>> in((size_t) pools), on((size_t) pools);
    for (const int32_t i : off)
        if (pres[(size_t) i] < 0) in[pool_of((size_t) i)].push_back(i);
    for (size_t i = 0; i < pres.size(); ++i)
        if (pres[i] >= 0 && !in[pool_of(i)].empty()) on[pool_of(i)].push_back((int32_t) i);
    std::vector<std::array<int32_t, 3>> due;   // (peer slot, its expert, the expert it takes)
    for (int64_t p = 0; p < pools; ++p) {
        std::vector<int32_t>& a = in[(size_t) p];
        std::vector<int32_t>& b = on[(size_t) p];
        const size_t n = std::min(a.size(), b.size());
        if (n == 0) continue;
        std::sort(a.begin(), a.end(), [&](int32_t x, int32_t y) { return better(x, y) || (!better(y, x) && x < y); });
        std::partial_sort(b.begin(), b.begin() + (ptrdiff_t) n, b.end(),
                          [&](int32_t x, int32_t y) { return better(y, x) || (!better(x, y) && x > y); });
        for (size_t k = 0; k < n && better(a[k], b[k]); ++k) due.push_back({pres[(size_t) b[k]], b[k], a[k]});
    }
    if (due.empty()) return true;
    if (peer_defer) {   // the prompt read that follows lends the peer's coldest slots and refills them: no copy here
        peer_due.insert(peer_due.end(), due.begin(), due.end());
        peer_due_off += (int64_t) off.size();
        return true;
    }
    std::vector<std::pair<int32_t, int32_t>> want;
    for (const auto& d : due) want.emplace_back(d[0], d[2]);
    int64_t moved = 0;
    if (!peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    basalt::log::info("basalt serve", "elastic KV: the peer took %lld of the %zu experts the KV moved off CUDA0 (%.1f ms)",
                      (long long) moved, off.size(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

// The prompt split lent the peer's slots `lent` (expert, slot): a due handoff into one of them gives the slot its new
// expert, so the loan's refill copies that one instead of the old
void QfnRuntime::peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent) {
    if (peer_due.empty()) return;
    std::vector<int32_t> at((size_t) peer.cache().slots(), -1);   // slot -> its entry in `lent`
    for (size_t j = 0; j < lent.size(); ++j)
        if (lent[j].second >= 0 && lent[j].second < (int32_t) at.size()) at[(size_t) lent[j].second] = (int32_t) j;
    size_t kept = 0;
    for (const auto& d : peer_due) {
        const int32_t j = d[0] >= 0 && d[0] < (int32_t) at.size() ? at[(size_t) d[0]] : -1;
        if (j >= 0 && lent[(size_t) j].first == d[1] && host_res[(size_t) d[2]] < 0) {
            lent[(size_t) j].first = d[2];
            ++peer_due_lent_n;
        } else {
            peer_due[kept++] = d;
        }
    }
    peer_due.resize(kept);
}

// before the first window: the due handoffs no loan took are copied now
bool QfnRuntime::peer_due_apply(std::string& e) {
    peer_defer = false;
    if (peer_due.empty() && peer_due_lent_n == 0) return true;
    const auto t0 = Clock::now();
    std::vector<std::pair<int32_t, int32_t>> want;
    const std::vector<int32_t>& pres = peer.residency();
    for (const auto& d : peer_due)
        if (pres[(size_t) d[1]] == d[0] && pres[(size_t) d[2]] < 0 && host_res[(size_t) d[2]] < 0) want.emplace_back(d[0], d[2]);
    peer_due.clear();
    int64_t moved = 0;
    if (!want.empty() && !peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    basalt::log::info("basalt serve", "elastic KV: the peer took %lld of the %lld experts the KV moved off CUDA0 (%lld "
                      "with the prompt's loan, the rest in %.1f ms)", (long long) (moved + peer_due_lent_n), (long long) peer_due_off,
                      (long long) peer_due_lent_n,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    peer_due_lent_n = 0;
    peer_due_off = 0;
    return true;
}

// gpu-mode pool: the card a session was carved on: a replica's device for its solo session and for that card's
// slot sessions (the objects load/sessions.cpp carved), 0 for everything else (card 0's sessions, and any session
// this runtime does not own).  It is the replica's `st.dev`, so a nonzero value doubles as the device to be on.
int QfnRuntime::session_card(const basalt::core::SessionState& s) {
    for (const auto& rp : replicas) {
        const engine_local::Replica& r = *rp;
        if (&r.st.ss == &s) return r.st.dev;
        for (const auto& u : r.slot_ss)
            if (u.get() == &s) return r.st.dev;
    }
    return 0;
}

// EK11: the same mapping as session_card's, in the card-index space the per-card K/V and park state is indexed by:
// replica ci (cards index ci + 1) owns the sessions of replicas[ci]; 0 for card 0's and unknown ones
int QfnRuntime::session_card_index(const basalt::core::SessionState& s) {
    for (size_t ci = 0; ci < replicas.size(); ++ci) {
        const engine_local::Replica& r = *replicas[ci];
        if (&r.st.ss == &s) return (int) ci + 1;
        for (const auto& u : r.slot_ss)
            if (u.get() == &s) return (int) ci + 1;
    }
    return 0;
}

// gpu-mode pool (EK3): the grow of a replica session's K/V (a replica card's solo session or one of that card's
// slots): only that card's free VRAM above `o.vram_reserve_mib` (and, EK10a/EK11, above the card's replica-card
// K/V margin, set at load: the display margin when the card drives a display, the `--exp card1_kv_margin_mib`
// value when given, 0 otherwise) pays for the cells.  The card's expert cache is NEVER
// shrunk (its workers must not fall back to the one shared CPU pool), so there is no drain, no park, no cache
// floor and no regrow here: what the free VRAM cannot pay for is refused the way card 0 refuses at its cache
// floor - the card's own `kv_short_c` entry with the error.  That flag is the card's own (EK4, EK11: one per
// card), never card 0's `kv_short` nor another card's: the cards' fits run concurrently under different locks
// (each card's own worker mutex, or a CardHold on that card), so one shared bool would be a data race and a
// cross-card clobber (review EK3 F1).  This fit clears the session's card's entry at its entry and sets it true
// only on a refusal; the fit and its reader run on one thread under the same card's lock, so whoever reads that
// entry under a replica refusal reads this fit's answer.  The readers, and what each does:
// round_prologue's replica iterations stop that slot (BDONE "length"); make_room's replica fit declines that
// prompt (Flow::next, the engine as is); the admission copy in slots.cpp fails the admission (BADM says done,
// the reply ends with what it produced, the engine runs on).  EK10b adds one answer with no flag and no error:
// the room refusal of a BATCH SLOT on the card's round worker (`slot` >= 0, Runtime::on_round_worker) is card 0's
// ask contract - it raises the slot's `park_need1` entry for the command thread's card1_park_service and returns
// false with `e`
// empty and the card's flag false, so round_prologue waits the slot (kv_wait) instead of stopping it; once a service
// since the wait's first ask has given nothing, the same refusal comes back the real one, flag and error set.
// Nothing of card 0's is touched, so its fit flags
// (`park_asked`, `loan_short_b`, `park_futile` and `kv_short`) stay untouched.  `kv_moves` stays card 0's counter.
// Runs on the session's card; the log and error text name that card's device.
bool QfnRuntime::kv_fit_card1(basalt::core::SessionState& s, int64_t cells, std::string& e, int64_t min_cells,
                              int slot) {
    const int cc = session_card_index(s);   // EK11: the card whose kv_short_c entry and park counters this fit uses
    kv_short_c[(size_t) cc] = false;   // EK4: this fit's answer starts fresh: a reader never sees an earlier refusal
    const int dev = session_card(s);   // the device this card's arenas, free VRAM and text speak of
    const basalt::core::OnDevice on(dev);   // its arenas and its free-VRAM reading, whoever calls
    cells = std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    // EK4 (review F3): `min_cells` (what the caller's next window or read must have, -1: no minimum) is the
    // partial-fit floor here as it is in card 0's fit: when `cells` does not fit the room but
    // max(min_cells, what is backed) does, grow to that; refuse only when even that does not fit.
    // No search, one fallback ask, like card 0's one partial fit.
    const int64_t low = min_cells < 0 ? -1 : std::min<int64_t>(std::max<int64_t>(min_cells, kv_floor), s.max_cells);
    int64_t want = cells;
    int64_t add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
    if (add <= 0) return true;
    const auto t0 = Clock::now();
    const int64_t had = basalt::core::session_kv_cells(s);
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // EK10c (review F3): the switch reads once (static, as pool_cards.cpp's card_fair/round_trace): exp_flag
    // builds a std::string and searches a map, and this fit runs on the card's decode path every waiting round
    static const int64_t park_wait_ms = (int64_t) basalt::core::exp_flag("card1_park_wait_ms", 2000);
    // EK11b (review F7): EK11's `max(flag, 2 x the most recent read run)` was unbounded and sticky, and priced the
    // wait on the PREVIOUS run.  Instead: the command thread only reaches card1_park_service between commands and
    // at the prompt-read runs' boundaries (serve/prompt_read.cpp), so a read run IN PROGRESS (read_run_started_ms)
    // delays every service by its whole length and the wait continues - its service comes when the run ends.  The
    // wait ends for real past the flag with no run in progress, and never past `card1_park_wait_max_ms` since the
    // ask, whatever a run does
    static const int64_t park_wait_max_ms = (int64_t) basalt::core::exp_flag("card1_park_wait_max_ms", 60000);
    // EK10a (EK11): the replica-card K/V margin OF THIS CARD stays outside the elastic K/V's reach on top of the
    // reserve: sessions.cpp decided it per card at load (the desktop margin when the card drives a display, the
    // `--exp card1_kv_margin_mib` value when given, 0 otherwise)
    const int64_t margin_b =
        cc >= 1 && (size_t) cc <= replicas.size() ? replicas[(size_t) cc - 1]->kv_margin_mib << 20 : 0;
    const int64_t room = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20) - margin_b);
    if (add > room) {
        const int64_t part = low < 0 ? cells : std::max(low, had);   // already-backed cells count as fitting
        const int64_t add2 = part >= cells ? add : (int64_t) basalt::core::session_kv_grow_bytes(s, part);
        if (part >= cells || add2 > room) {   // min_cells < 0 or too big too: the wall
            // EK10b: a batch slot's room refusal on the card's round worker is card 0's ask (kv_fit's ask_park
            // mirrored, that card's own atomics only): raise the slot's park_need1 to the shortfall and refuse with
            // `e` empty and the card's flag false = "wait" (round_prologue marks kv_wait, the command thread's
            // card1_park_service parks).  A service since this wait's first ask that gave nothing (park_ask_served,
            // batch.cpp keeps it across the wait) is the old park() returning 0: the ask ends and the refusal below
            // is the real one, so a futile wait still stops the reply "length".  EK10b3 bounds the wait a service
            // never reaches: still unserved (the card's park_served_c at the first ask's mark) past the bound above
            // with no read run in progress - or past `card1_park_wait_max_ms` since that first ask (park_ask_at1),
            // EK11b - the ask ends too and the refusal below is the real one -
            // a long command away from dispatch (a card-0 read not running beside decoding) cannot leave the slot
            // waiting silent.  A failed map never asks: parking cannot pay
            // for it.  Off the round worker (the read's and the admission's fits) nothing changes.
            const int64_t short_b = add - room;
            // EK10c4: when min_cells gave a real partial target (part < cells, so add2 = its grow < the full add), ask for that
            // shortfall (add2 - room) instead of the full grow's: the service then parks only what the slot must have, as make_room
            // asks for kv_card1_short_bytes(kv_need + kKvWindowCells).  part >= cells keeps add2 == add (line above): no change there.
            const int64_t ask_b = add2 < add && add2 > 0 ? add2 - room : short_b;
            if (slot >= 0 && on_round_worker && ask_b > 0) {
                const int64_t served1 = park_served_c[(size_t) cc].load(std::memory_order_acquire);
                if (park_ask_served[(size_t) slot] >= 0 && served1 > park_ask_served[(size_t) slot] &&
                    park_last_given_c[(size_t) cc].load(std::memory_order_relaxed) <= 0) {
                    park_ask_served[(size_t) slot] = -1;   // the wait is over: the next one asks fresh
                    // EK10c: and the wait's bytes go with it - a service parks only for the asks of waiting slots
                    park_need1[(size_t) slot].store(0, std::memory_order_release);
                } else {
                    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                               Clock::now().time_since_epoch()).count();
                    if (park_ask_served[(size_t) slot] < 0) {   // the wait's first ask marks the served count
                        park_ask_served[(size_t) slot] = served1;
                        park_ask_at1[(size_t) slot] = now_ms;   // EK10b3: and its time
                    } else if (served1 > park_ask_served[(size_t) slot] &&
                               park_last_given_c[(size_t) cc].load(std::memory_order_relaxed) > 0) {
                        // EK10c: a service ran since the first ask and gave room, but the grow still does not fit:
                        // the futile check and the card1_park_wait_ms bound count from THAT service, not the ask
                        park_ask_served[(size_t) slot] = served1;
                        park_ask_at1[(size_t) slot] = now_ms;
                    } else if (served1 == park_ask_served[(size_t) slot]) {
                        // EK11b (review F7): past `card1_park_wait_ms` the wait ends for real only while no
                        // prompt-read run is in progress (that run is what delays the service, and its service
                        // comes when the run ends); the hard cap ends it past `card1_park_wait_max_ms` since the
                        // ask whatever a run does
                        const int64_t waited_ms = now_ms - park_ask_at1[(size_t) slot];
                        const bool read_running = read_run_started_ms.load(std::memory_order_relaxed) > 0;
                        if ((waited_ms >= park_wait_ms && !read_running) || waited_ms >= park_wait_max_ms) {
                            // EK10b3: the first ask has gone unserved past the bound: end the wait, the refusal is
                            // the real one - round_prologue's stop ends the reply "length" like the futile one does
                            park_ask_served[(size_t) slot] = -1;   // the wait is over: the next one asks fresh
                            park_need1[(size_t) slot].store(0, std::memory_order_release);   // EK10c: with its ask
                            kv_short_c[(size_t) cc] = true;
                            e = "CUDA" + std::to_string(dev) + " has no free VRAM for more K/V and no park came "
                              "within " + std::to_string(waited_ms) + " ms";
                            return false;
                        }
                    }
                    // EK10c: the ask is the slot's own entry (its worker writes it, card1_park_service only reads):
                    // a wait that ends without a service clears its bytes with it, so no stale ask outlives the wait
                    park_need1[(size_t) slot].store(ask_b, std::memory_order_release);
                    return false;   // the ask: no `e`, no flag - round_prologue waits the slot
                }
            }
            kv_short_c[(size_t) cc] = true;
            e = "CUDA" + std::to_string(dev) + " has no free VRAM for more K/V (it keeps every expert)";
            return false;
        }
        want = part;   // the partial fit: the most that fits between the minimum and `cells` that needs no search
        add = add2;
    }
    basalt::core::KvMapTimes tmap;
    // EK4 (review F2): a failed map is a refusal too: with the flag set, round_prologue stops the slot as
    // "length", make_room declines the prompt and the admission copy fails the admission - a flag-less false
    // would instead take the prologue's hard-error return and end the worker, and the engine, over it
    if (!basalt::core::session_kv_map(s, want, e, &tmap)) {
        kv_short_c[(size_t) cc] = true;
        e = "CUDA" + std::to_string(dev) + " could not map more K/V: " + e;
        return false;
    }
    basalt::log::info("basalt serve", "pool CUDA%d elastic KV: %lld -> %lld of %lld asked cells backed (+%.0f MiB) "
                         "from %.0f MiB free above the reserve, in %.1f ms (map %.1f ms, zero/fill %.1f ms)",
                     dev,
                     (long long) had, (long long) basalt::core::session_kv_cells(s), (long long) cells,
                     (double) add / 1048576.0, (double) room / 1048576.0,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                     tmap.vmm_ms, tmap.fill_ms);
    return true;
}

// EK10a: what the command thread parks a replica idle conversation FOR: the same room the fit above compares against
// (`session_kv_grow_bytes` against the card's free VRAM above the reserve), so `park_idle(need = this)` gives the
// retry the exact shortfall.  Called right after a `kv_fit_card1` that refused with the card's `kv_short_c` entry,
// on the same thread
// under the same card's lock, so `free` is that refusal's reading.  0 when the grow itself already fits (a map
// failure: parking cannot pay for it) or `s` is not a replica session.
int64_t QfnRuntime::kv_card1_short_bytes(basalt::core::SessionState& s, int64_t cells) {
    const basalt::core::OnDevice on(session_card(s));
    cells = std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    const int64_t add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
    if (add <= 0) return 0;
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // EK10a: the room of the fit this follows, this card's K/V margin included, so the park's `need` is the fit's
    // shortfall (EK11: the very margin of the fit above, from the Replica)
    const int cc = session_card_index(s);
    const int64_t margin_b =
        cc >= 1 && (size_t) cc <= replicas.size() ? replicas[(size_t) cc - 1]->kv_margin_mib << 20 : 0;
    const int64_t room = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20) - margin_b);
    return std::max<int64_t>(0, add - room);
}

// `shrink` false: only VRAM that is free now (a prompt read is running beside the windows, its loan in the
// cache's last slots) - false with `e` empty when that is not enough
// `min_cells`: when `cells` would take the cache below its floor, as many as leave it, down to these
// `may_park` false (card 0's round worker, 6d8): nothing is parked here, parking is the command thread's; a park
// that would have let the grow through asks it (park_want) and refuses the grow with `e` empty and kv_short false,
// so round_prologue waits the slot instead of stopping it
// `no_park` true (make_room's pre-grow ahead of a prompt read): neither - no conversation is parked here and none is
// asked for.  Where a park would have been tried it goes on as if the park had given nothing: to the `min_cells`
// partial fit and then to the floor refusal (kv_short), which for that caller is a headroom it did not get.  The
// cells it buys are an estimate of a read that has not started, and parking is the one refusal that costs an idle
// conversation its K/V.  `no_park` wins over `may_park` (kv_park_policy.hpp); every caller that does not pass it
// behaves exactly as before it existed
bool QfnRuntime::kv_fit(basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink, int64_t min_cells,
                        bool may_park, int slot, bool no_park) {
    // gpu-mode pool (EK3): a card-1 session's cells come from its own card's free VRAM only.  Routed BEFORE the
    // resets below: a card-1 fit touches none of card 0's fit flags.  Without a floor its sessions are carved whole
    // (no arenas) and there is nothing to fit: returning true here as well keeps a card-1 session out of card 0's
    // body even then - its clears of `kv_short`, `park_asked`, `park_futile`, `loan_short_b` at the top run on the
    // caller's lock, and the admission copy's fit of a card-1 slot (slots.cpp's C2) holds card 1's, not card 0's
    // (EK4: the card-1 path never touches card 0's flags, and never did belong in this body at all).
    if (session_card(s) != 0) return kv_floor <= 0 || kv_fit_card1(s, cells, e, min_cells, slot);
    kv_short = false;
    park_asked = 0;
    park_futile = false;
    loan_short_b = 0;
    const KvPark park_at = kv_park_policy(may_park, no_park);
    if (kv_floor <= 0) return true;
    cells = std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    int64_t add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
    if (add <= 0) return true;
    const auto t0 = Clock::now();
    const int64_t had = basalt::core::session_kv_cells(s);
    const int64_t before = xcache.slots();
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    int64_t room = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20));
    // a grow free VRAM already covers maps without a drain, as the no-shrink path beside a prompt read does; the
    // drain is only for when it does not, and its frees show in the free-VRAM reading only once it has run
    if (add > room) {
        if (!shrink) { e.clear(); loan_short_b = add - room; return false; }   // the (L) wait: its MiB short
        if (!kv_drain(e)) return false;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        room = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20));
    }
    // the KV of idle conversations whose time is up goes before the expert cache's slots, any idle one's before
    // a refusal
    int64_t parked = 0;
    auto park = [&](bool any) {
        const int64_t got = add > room ? park_idle(&s, add - room, any, e) : 0;
        if (got > 0) {
            parked += got;
            basalt::core::gpu_mem_info(&free_b, &total_b);
            room = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20));
        }
        return got >= 0;
    };
    // `may_park` false: ask the command thread to park (its card0_park_service, commands.cpp) and refuse the grow
    // without stopping the slot.  Nothing looks for a parkable conversation here: idle_list reads the command
    // thread's conversation state (solo_busy, solo_out, live, live_ok, park_keep, the bs[] cached/partial marks),
    // which it writes without card 0's lock, and its park_idle re-runs idle_list under the hold.  A slot short of
    // K/V with nothing parkable therefore waits one service before the shrink, the floor or the stop: only under
    // KV pressure, and round_prologue logs the wait.  A service since this wait's first ask that gave nothing back
    // is the old `park()` returning 0: the slot goes on without asking again (park_ask_served, logs it once).
    auto ask_park = [&](bool any) {
        const int64_t short_b = add - room;
        if (short_b <= 0) return false;
        if (slot >= 0 && park_ask_served[(size_t) slot] >= 0 &&
            park_served.load(std::memory_order_acquire) > park_ask_served[(size_t) slot] &&
            park_last_given.load(std::memory_order_relaxed) <= 0) {
            park_ask_served[(size_t) slot] = -1;   // the wait is over: the next one asks fresh
            park_futile = true;
            return false;
        }
        park_asked = short_b;
        if (park_want.load(std::memory_order_acquire) <= 0)   // the first ask of this wait: the wait times from here
            park_want_at.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   Clock::now().time_since_epoch()).count(), std::memory_order_relaxed);
        if (slot >= 0 && park_ask_served[(size_t) slot] < 0)
            park_ask_served[(size_t) slot] = park_served.load(std::memory_order_acquire);
        if (any) park_want_any.store(true, std::memory_order_relaxed);   // the service parks with the asks' OR-ed policy
        for (int64_t had = park_want.load(std::memory_order_acquire); short_b > had;
             had = park_want.load(std::memory_order_acquire))
            park_want.compare_exchange_weak(had, short_b, std::memory_order_release);
        return true;
    };
    // the park before the shrink: `Ask` is the round worker's, `Here` the command thread's old park(false), and
    // `None` (a `no_park` fit) skips both and goes on as if the park had given nothing
    if (kv_parks(park_at)) {
        if (park_at == KvPark::Ask) { if (ask_park(false)) return false; }   // whose time is up, like the old park(false)
        else if (!park(false)) return false;
    }
    if (add > room && xcache.segmented()) {
        const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        auto keep_for = [&](int64_t a) {
            return std::max<int64_t>(0, (xcache.mapped_bytes() - (a - room)) / gran * gran);
        };
        const int64_t floor = cache_floor_slots();
        auto leaves_floor = [&](int64_t c) {
            const int64_t a = (int64_t) basalt::core::session_kv_grow_bytes(s, c);
            return a <= room || xcache.slots_after_shrink(keep_for(a)) >= floor;
        };
        if (!leaves_floor(cells) && kv_parks(park_at)) {   // the same two at the floor; `None` goes on to the partial fit
            if (park_at == KvPark::Ask) { if (ask_park(true)) return false; }   // any idle one, like the old park(true)
            else if (!park(true)) return false;
        }
        if (!leaves_floor(cells)) {
            // the most cells on the 256-cell grid that leave it, down to `min_cells`
            int64_t best = -1;
            if (min_cells > 0 && min_cells < cells && leaves_floor(min_cells)) {
                best = min_cells;
                for (int64_t lo = min_cells / 256 + 1, hi = cells / 256; lo <= hi;) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (mid * 256 > min_cells && leaves_floor(mid * 256)) { best = mid * 256; lo = mid + 1; }
                    else hi = mid - 1;
                }
            }
            if (best < 0) {
                kv_short = true;
                const int64_t want = min_cells > 0 && min_cells < cells ? min_cells : cells;
                e = "elastic KV: " + std::to_string(want) + " cells of KV (+" +
                    std::to_string((int64_t) basalt::core::session_kv_grow_bytes(s, want) >> 20) +
                    " MiB) would take the expert cache below the " + std::to_string(floor) +
                    " slots the next prompt chunk needs (" + std::to_string(xcache.slots()) + " now, " +
                    std::to_string(room >> 20) + " MiB free above the reserve)";
                return false;
            }
            cells = best;
            add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
        }
    }
    if (add > room && xcache.segmented()) {
        // whole tail segments: everything from the first one at or past `keep` goes
        const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        const int64_t keep = std::max<int64_t>(0, (xcache.mapped_bytes() - (add - room)) / gran * gran);
        // --exp sanitize_waits=1: a shrink that uncovers an expert takes it out of VRAM, and the doorbell window
        // needs the host mid-graph: refuse like the floor does (kv_short - the request ends, the engine runs on)
        if (basalt::core::sanitize_waits() && shrink_loses_experts(host_res, xcache.slots_after_shrink(keep))) {
            kv_short = true;
            e = "--exp sanitize_waits=1: the elastic KV grow would take experts out of VRAM (the doorbell window needs the host mid-graph)";
            return false;
        }
        if (kv_keep_routed && !move_routed_below(xcache.slots_after_shrink(keep), "elastic KV", e)) return false;
        if (!xcache.shrink(keep, e)) return false;
        const int64_t live = xcache.slots();
        std::vector<int32_t> off;
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
                off.push_back((int32_t) i);
            }
        res_upload();
        relend();
        // a long prompt's cells take a block of CUDA0's cache: its experts go to the peer; a short request's few
        // are left to the adaptive rounds
        if (cells - had >= kPeerTakeCells && !peer_take(off, e)) return false;
    }
    basalt::core::KvMapTimes tmap;
    if (!basalt::core::session_kv_map(s, cells, e, &tmap)) { e = "elastic KV: " + e; return false; }
    if (parked > 0 && !cache_regrow(e)) return false;   // the rest of what they held is the cache's again (a `no_park` fit never reaches it: it parked nothing)
    ++kv_moves;
    basalt::log::info("basalt serve", "elastic KV: %lld cells backed (+%.0f MiB), the expert cache %lld -> %lld "
                         "slots, in %.1f ms (map %.1f ms, zero/fill %.1f ms)",
                     (long long) basalt::core::session_kv_cells(s),
                 (double) add / 1048576.0, (long long) before, (long long) xcache.slots(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), tmap.vmm_ms, tmap.fill_ms);
    kv_ceiling_note();
    return true;
}

// gpu-mode pool (EK3): a card-1 session gives its cells past `cells` back: only its own arenas are unmapped (the
// same call card 0's release makes) and the card's free VRAM grows; nothing regrows and no cache is touched.  Its
// callers, each under its card's hold: make_room's `release_room` for a replica read, and (EK4) the admission
// copy in slots.cpp - the target slot's tail past `upto + kKvGrowCells` and the read session down to the floor
// in (C2), before that fit (EK7), so a long prompt's copy needs free VRAM for one copy, not two.  The paths
// that release card 0's cells (card 0's admission copy at slots.cpp:406, make_room's
// handoff and kv_give_back) stay card 0's, each keeping its own comment's reason.
bool QfnRuntime::kv_release_card1(basalt::core::SessionState& s, int64_t cells, std::string& e) {
    const auto t0 = Clock::now();
    const int64_t had = basalt::core::session_kv_cells(s);
    const basalt::core::OnDevice on(session_card(s));   // its arenas, whoever calls
    if (!basalt::core::session_kv_unmap(s, cells, e)) { e = "elastic KV: " + e; return false; }
    basalt::log::info("basalt serve", "pool CUDA%d elastic KV: %lld -> %lld cells given back, in %.1f ms",
                     session_card(s),
                     (long long) had, (long long) basalt::core::session_kv_cells(s),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

bool QfnRuntime::kv_release(basalt::core::SessionState& s, int64_t cells, std::string& e) {
    if (kv_floor <= 0) return true;
    cells = std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    if (basalt::core::session_kv_bytes_for(s, basalt::core::session_kv_cells(s)) <=
        basalt::core::session_kv_bytes_for(s, cells)) return true;
    // gpu-mode pool (EK3): a card-1 session: its own arenas only, down to the asked cells - no kv_drain (that one
    // waits card 0's commit and adaptive machinery), no cache_regrow and no cache of any kind: its card's cache
    // never lent a segment, so there is nothing to refill.  The caller holds the card's round lock (CardHold, or
    // its worker's own), so the unmap stays off the card's windows.
    if (session_card(s) != 0) return kv_release_card1(s, cells, e);
    const auto t0 = Clock::now();
    if (!kv_drain(e)) return false;
    const int64_t before = xcache.slots(), had = basalt::core::session_kv_cells(s);
    if (!basalt::core::session_kv_unmap(s, cells, e)) { e = "elastic KV: " + e; return false; }
    if (!cache_regrow(e)) return false;
    ++kv_moves;
    basalt::log::info("basalt serve", "elastic KV: %lld -> %lld cells backed, the expert cache %lld -> %lld "
                         "slots, in %.1f ms", (long long) had, (long long) basalt::core::session_kv_cells(s),
                 (long long) before, (long long) xcache.slots(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    kv_ceiling_note();
    return true;
}

// the elastic KV's spare cells back to the expert cache: every session keeps what it holds (the solo session
// `ss_keep` cells, a decoding slot its next window too), idle ones first; `skip` and slot `skip_slot` are left
// alone, and it stops once `enough` (if set) is true
bool QfnRuntime::kv_give_back(int64_t ss_keep, const basalt::core::SessionState* skip, int skip_slot, const std::function<bool()>& enough, int64_t& given, std::string& e) {
    std::vector<basalt::core::SessionState*> sess;
    std::vector<basalt::program::KvHold> holds;
    auto add = [&](basalt::core::SessionState& s, int64_t keep, bool active) {
        if (&s == skip) return;
        for (size_t i = 0; i < sess.size(); ++i)
            if (sess[i] == &s) {
                holds[i].keep = std::max(holds[i].keep, keep);
                holds[i].active = holds[i].active || active;
                return;
            }
        sess.push_back(&s);
        holds.push_back({basalt::core::session_kv_cells(s), keep, active});
    };
    add(ss, ss_keep, false);
    for (size_t b = 0; !bslot_ss.empty() && b < bslot_ss[0].size() && b < bs.size(); ++b) {
        if ((int) b == skip_slot) continue;
        const BSlot& sb = bs[b];
        add(*bslot_ss[0][b], std::max<int64_t>((int64_t) sb.ids.size(), sb.active ? sb.p + kKvWindowCells : 0),
            sb.active);
    }
    for (const auto& [i, keep] : basalt::program::kv_giveback_order(holds, kv_floor)) {
        if (holds[(size_t) i].backed < 0) continue;
        if (!kv_release(*sess[(size_t) i], keep, e)) return false;
        given += holds[(size_t) i].backed - basalt::core::session_kv_cells(*sess[(size_t) i]);
        if (enough && enough()) break;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
