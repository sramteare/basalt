// src/models/qwen4exp/serve/read_card.hpp - which card a request's prompt is read on.  Pure: serve/qfn_restore.cpp
// hands it what the request knows (the card its slot is on) and what the runtime knows about that card, and the
// request takes its read side from the answer.  With `--exp card1_reads=1` a card-1 slot's prompt is read on card 1
// under the conditions of `read_card_for`; every other read, and every read without the flag, runs on card 0.  This
// is the single place that decides.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// How a prompt read lays out beside a decoding card: the pure rule of c334eaf2 ("a prompt read beside decoding
/// slots keeps its buffers in memory of its own").  NOT beside (the read has the card to itself): `alone_loan`, it
/// lends cache slots as an idle engine does.  Beside and the card has room for the read's own buffers
/// (`arena_fits`): `beside_own_arena`, the layout sits in that region and lends no cache slot.  Beside with no room:
/// the fall-through to lending needs card 0 AND `loan_allowed_beside` - the card's `ReadCard::loan_fallback`, what
/// `lend`'s no-room path checks (prompt.cpp:368): card 0 (`true`) falls through to `alone_loan`, any other card
/// (`card != 0`, `loan_fallback = false`, pool_cards.cpp init_read_card) REFUSES: a loan beside
/// card 1's decode would evict
/// experts its own decoding slots use, so that read ends rather than lends.  (`keep_loan`, the `beside_loan` exp at
/// prompt.cpp:295, is the other use of `loan_fallback`: it lets the ARENA-FITS path lend instead, and is ignored
/// where `loan_fallback` is false, prompt.cpp:304 - it is not this no-room gate.)  A8c uses it at the pick: a card-1
/// `refuse` there means "do not choose card 1 beside its decode"; `lend`'s own refusal remains only the backstop.
enum class ReadForm { alone_loan, beside_own_arena, refuse };
inline ReadForm read_form_for(int card, bool beside, bool arena_fits, bool loan_allowed_beside) {
    if (!beside) return ReadForm::alone_loan;
    if (arena_fits) return ReadForm::beside_own_arena;
    return card == 0 && loan_allowed_beside ? ReadForm::alone_loan : ReadForm::refuse;
}

/// Which card reads the prompt of a request admitted to a slot on card `slot_card` (-1: no slot, a plain GEN).
/// Card 0 unless ALL of: the per-card reads are enabled, the slot is on another card (slot_card >= 1), that card's
/// read side is built (`card_ready`), no slot of that card is decoding (`card_has_active_slot` false) or that card's
/// beside mode is on and its own buffers fit, the request is the pool's copy admission (`copy_admission`), it carries
/// no pictures (`has_image` false), no slot decodes on the command thread (`slots_on_command_thread` false) and its
/// read is not split over peer stages (`split_read` false).
/// Why each condition:
/// - `enabled` is the `card1_reads` experiment flag AND the build having the slot copies and gates a card-1 read
///   needs (`QfnRuntime::kCard1ReadsBuilt`, true since A7b): with the flag off the engine reads every prompt on
///   card 0 exactly as it did before the feature, so it stays switchable without a rebuild.
/// - `slot_card >= 1`: a plain GEN has no slot (-1, no card at all) and a slot already on card 0 belongs there; a
///   negative `slot_card` must never be returned.
/// - `card_ready`: a read can only run on a card whose read side (its `ReadCard` entry) exists; until a replica
///   card's read side is built only card 0 has one.
/// - `card_has_active_slot`: without `beside_enabled`, a read on a card whose slot decodes would take that card's
///   experts out of VRAM beside the decode, so such a read stays on card 0.  With `beside_enabled`, card >= 1 may read
///   beside its own decode only when `beside_fits` says its own buffers fit, so it keeps its experts and lends none.
/// - `copy_admission`: only the pool's copy admission (`admits_first_in_batch`, src/program/serve/admission.hpp)
///   reads in a read session and copies the prompt into the slot; any other request decodes where its read ran, so
///   its read is not a copy to move onto another card.
/// - `has_image`: picture rows reach only card 0's Prefill (qfn_image.cpp:104, runtime_.sp.embd_rows); a request
///   with images is read on card 0.
/// - `slots_on_command_thread`: a slot that decodes on the command thread (Runtime::batch_on_here()) would stop for
///   the whole read on another card.
/// - `split_read`: a prompt read split over peer stages (`split_ready`) starts on card 0's Prefill as the head
///   stage; whether pool can have one is not established, so such a read stays on card 0.
inline int read_card_for(int slot_card, bool enabled, bool card_ready, bool card_has_active_slot, bool copy_admission,
                         bool has_image, bool slots_on_command_thread, bool split_read,
                         bool beside_enabled = false, bool beside_fits = false) {
    if (!enabled || slot_card < 1 || !card_ready || !copy_admission || has_image || slots_on_command_thread ||
        split_read) return 0;
    if (!card_has_active_slot) return slot_card;
    return beside_enabled &&
           read_form_for(slot_card, true, beside_fits, false) == ReadForm::beside_own_arena ? slot_card : 0;
}

/// The chunk a card-1 beside read is PRICED at in the pick (A8c): `min(floor, cap, n rounded up to the 256 grid)`,
/// never below 256 - `lend`'s own floor (its `max(256, ...)` of the biggest fitting chunk, prompt.cpp:252).  The
/// pick passes its own `kBesideChunkFloor` and the per-card cap from `read_cap_for`; the whole result is floored
/// at 256 by the `max` (`lend` floors only its `lc`/`oc` terms, prompt.cpp:252/:257, not the cap), and an empty
/// prompt (n 0) is priced at the floor chunk too.
inline int64_t beside_fit_tokens(int64_t n, int64_t floor, int64_t cap) {
    return std::max<int64_t>(256, std::min({floor, cap, (n + 255) / 256 * 256}));
}

/// The chunk cap a read on `card` uses. Card 0 keeps the run-time cap, which follows its elastic K/V state; a card
/// >= 1 uses the constant fixed when its read side was built, so a card-1 read never follows card 0's later chunk
/// writes.
inline int64_t read_cap_for(int card, int64_t card0_cap, int64_t card_fixed_cap) {
    return card == 0 ? card0_cap : card_fixed_cap;
}

/// The lead card 0's book must hold over every other source to keep a read on card 0 (the default margin of
/// `stays_on_card0` below): a re-read worth avoiding.  A GPU check's figures: the RAM conversation cache parks a
/// read session a few tokens UNDER the prompt (47959 read, "parked 47958"; on return "47954 reused + 24 read"),
/// so a lead of one to a few tokens against the cache is not a real reason to read beside card 0's decode.
inline constexpr int64_t kCard0BookMargin = 1024;

/// The stay margin ACTUALLY to pay for one pick (A7f, percard-g1 review S1): the margin is the price of reading
/// BESIDE card 0's decode - a lead of a few tokens is not worth a read running next to card 0's windows.  With card 0
/// idle there is no decode to avoid, so the price is 0: every positive lead of card 0's book keeps the read there,
/// as before the margin existed (with the margin always on, a 1000-token conversation in an idle card 0's book and
/// nothing anywhere else lost its whole reuse: the read went to token 0 on card 1).
inline int64_t stay_margin(bool card0_decoding, int64_t margin) { return card0_decoding ? margin : 0; }

/// Keep a read that `read_card_for` sent to a card other than 0 back on card 0?  True when card 0's read session's
/// book (`card0_book` > 0) beats EVERY other source - the chosen card's book (`card1_book`), the idle slots
/// (`slots_best`), the RAM conversation cache (`cache_best`) and the disk tier (`disk_best`) - by MORE THAN
/// `margin` tokens; a lead within `margin`, and a tie, stay on the chosen card: nothing is gained by moving, and
/// the gap the margin covers stands for the re-read worth avoiding (kCard0BookMargin).  The margin applies ONLY to
/// this final comparison; no source's count changes by it.  The book is the one source tied to a card: a slot's
/// session is copied to whichever card reads (request_restore.cpp's slot source) - true of the pairs this ships
/// with, every pair of the two cards being a pair slot_copy_plan serves (read_card.hpp:131-144); a THIRD card's slot
/// into a read on another non-zero card is refused there (line :143, and copy_from_slot passes the refusal on,
/// slots.cpp:486-490) - and the cache and the disk tier are restored into the read session on either card, so only
/// a clearly longer start in card 0's book is a reason to read there.
inline bool stays_on_card0(int64_t card0_book, int64_t card1_book, int64_t slots_best, int64_t cache_best,
                           int64_t disk_best, int64_t margin) {
    return card0_book > 0 && card0_book - std::max({card1_book, slots_best, cache_best, disk_best}) > margin;
}

/// Does the pick's held slot scan have room to change the stay, so the `other_card_holds` wait is worth taking
/// (A7e r2 S1)? True when card 0's book beats the sources that need NO hold (the chosen card's book, the cache,
/// the disk) by more than `margin` with the slot count still 0: `stays_on_card0` is monotone NON-increasing in
/// `slots_best` (std::max grows with it, so the lead `card0_book - max(...)` can only shrink), so a false here is
/// false for EVERY scanned count and the scan under the holds cannot produce a stay - skipping it changes no bit.
inline bool slot_scan_needed(int64_t card0_book, int64_t card1_book, int64_t cache_best, int64_t disk_best,
                             int64_t margin) {
    return stays_on_card0(card0_book, card1_book, 0, cache_best, disk_best, margin);
}

/// Does a slot decode on the card a prompt is read on (so the read shares that card)?  Card 0 keeps its own rule
/// (`card0_rule`: Runtime::reads_beside_decoding(), which also counts slots this thread runs windows for); any
/// other card: one of ITS slots is active (`card_active`).  A card 1 read never counts card 0's slots: they
/// decode on another card.
inline bool read_beside_for(int card, bool card0_rule, bool card_active) {
    return card == 0 ? card0_rule : card_active;
}

/// How a slot copy runs, from the card the request's prompt is read on and the card the slot is on.
enum class SlotCopy {
    card0_direct,   ///< both card 0: card 0's own branch (device to device, elastic K/V)
    staged,         ///< through host images: the read session's card on one side, the slot's card on the other
    refuse          ///< a pair no code path serves: the copy fails with an error
};

/// The read session -> a slot (`to_slot` true) or a slot -> the read session (false).
/// read 0, slot 0: card 0's own branch.  read 0, slot on another card: staged (as today).  Read and slot on the
/// SAME card other than 0: staged, on that one card.  Taking a card 0 slot INTO a read on another card
/// (`to_slot` false): staged, the slot's side saved under card 0's hold.  Everything else is refused: a read on a
/// card other than 0 never fills or takes from a slot of a third card, and never fills a card 0 slot (the read
/// runs on the slot's card).
inline SlotCopy slot_copy_plan(int read_card, int slot_card, bool to_slot) {
    if (read_card < 0 || slot_card < 0) return SlotCopy::refuse;
    if (read_card == 0) return slot_card == 0 ? SlotCopy::card0_direct : SlotCopy::staged;
    if (slot_card == read_card) return SlotCopy::staged;
    // a card 0 slot into a read on another card (a conversation that moved off card 0): staged, the slot's side
    // saved under card 0's hold.  The other way round stays refused: a read runs on its slot's card
    return !to_slot && slot_card == 0 ? SlotCopy::staged : SlotCopy::refuse;
}

/// The books of the read cards: `current` holds the book of card `loaded`; every other card's book waits on
/// `shelf` at its index.  Makes `want` the loaded card: the loaded card's book goes to its shelf place, `want`'s
/// comes off the shelf into `current` and its place is left empty (a default Book).  Nothing happens when `want`
/// is loaded already.  `want` and `loaded` must be valid shelf indices.
template <class Book>
void load_book(std::vector<Book>& shelf, int& loaded, int want, Book& current) {
    if (want == loaded) return;
    shelf[(size_t) loaded] = std::move(current);
    current = std::move(shelf[(size_t) want]);
    shelf[(size_t) want] = Book{};
    loaded = want;
}

/// The first cache slot a card lends to a prompt read whose buffers need `need` slots, out of ITS cache of `slots`
/// slots: the loan is the cache's tail.  -1: it cannot lend (nothing needed, or fewer than `floor_slots` would be
/// left).  The same test the start makes for card 0 (prompt.cpp, `fits_one` without the percentage cap).
inline int32_t read_loan_first(int64_t slots, int64_t need, int64_t floor_slots = 128) {
    if (need <= 0 || need + floor_slots > slots) return -1;
    return (int32_t) (slots - need);
}

/// The experts a loan from slot `first` takes out of a cache: the indices of `res` (layer * n_expert + expert ->
/// cache slot, negative: not held) whose slot is `first` or later, ascending.  Empty when `first < 0`.
inline std::vector<int32_t> tail_experts(const std::vector<int32_t>& res, int32_t first) {
    std::vector<int32_t> out;
    if (first < 0) return out;
    for (size_t i = 0; i < res.size(); ++i)
        if (res[i] >= first) out.push_back((int32_t) i);
    return out;
}

/// How two ascending expert lists overlap: the size of each and how many indices are in both
struct TailOverlap { int64_t a = 0, b = 0, both = 0; };
inline TailOverlap tail_overlap(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    TailOverlap o{(int64_t) a.size(), (int64_t) b.size(), 0};
    for (size_t i = 0, j = 0; i < a.size() && j < b.size();) {
        if (a[i] == b[j]) { ++o.both; ++i; ++j; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    return o;
}

/// May this checkpoint save be deferred (copied on the device now, written to RAM later)?  Only when the caller
/// asked, no layer split is on, and the reading card has a deferral buffer: a card without one saves at once.
inline bool defers_checkpoint(bool asked, bool no_stages, bool has_deferral) {
    return asked && no_stages && has_deferral;
}

/// Consecutive chunks grouped into Prefill runs, each the fewest whole chunks whose sum reaches `step` (at least one
/// chunk), the last run whatever is left.  The Prefill restarts its chunk grid at each run, so a run must be whole
/// chunks of the grid: cutting a chunk would change its rounding and re-apply the head in the middle of the read.
inline std::vector<int64_t> group_runs(const std::vector<int64_t>& chunks, int64_t step) {
    std::vector<int64_t> runs;
    int64_t sum = 0;
    for (const int64_t c : chunks) {
        sum += c;
        if (sum >= step) {
            runs.push_back(sum);
            sum = 0;
        }
    }
    if (sum > 0) runs.push_back(sum);
    return runs;
}

/// May this prompt read take the CPU expert pool?  Its base condition must hold, and a read on a card other than
/// card 0 gives the pool to card 0 whenever a card 0 slot is active.
inline bool lend_cpu_pool(bool base_ok, int read_card, bool card0_slot_active) {
    return base_ok && (read_card == 0 || !card0_slot_active);
}

/// Does a read that runs beside its card's decoding slots start with card 0's pre-read drains (its adaptive tier's
/// swaps in flight land, under card 0's hold)?  Only a read on card 0 (A8b): another card's worker runs only with
/// every expert resident on both cards (pool_cards.cpp pool_worker_gate),
/// so that read has no tier to drain, and `lend()`
/// drains what its own-buffer layout needs (prompt.cpp:323-324).
inline bool beside_predrain(int read_card) { return read_card == 0; }

/// Does a read that runs beside its card's decoding slots serve card 0's park asks (Runtime::card0_park_service)
/// as it goes?  A read on another card (A8b): it never returns to `dispatch`, the only other place that services
/// them (commands.cpp:162, :208), so a card-0 slot's ask would wait for the whole read.  A read on card 0 needs no
/// extra service: its thread runs card 0's own windows, whose prologue parks where it stands.  Card 1's asks are
/// served in card-0 reads too (EK10b2): that read's loop calls Runtime::card1_park_service directly at the same
/// boundary this gate guards.
inline bool beside_park_service(int read_card) { return read_card != 0; }

/// May a read that runs beside its card's decoding slots take a BYIELD - park the part read so far into a slot?
/// Only on card 0 (A7c's rule, kept by A8b): the park runs through paths written for card 0's K/V (`refill`, the
/// own-memory free and `park_read` with its `copy_to_slot` and `bslot_ss[0]`, prompt_read.cpp:252-288,
/// prompt.cpp:443-449).  A read on another card logs the refusal and reads on.
inline bool beside_take_byield(int read_card) { return read_card == 0; }

}  // namespace basalt::models::qwen4exp::serve
