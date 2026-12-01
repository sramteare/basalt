// tests/models/qwen4exp/serve/read_card_test.cpp - the pure read-card pick and the beside rule (read_card.hpp): a
// prompt is read on the slot's own card only when the feature is enabled, that card's read side is built, no slot
// of it decodes, and the request is the pool's copy admission without pictures, without slots on the command thread
// and without a read split over peer stages; every other combination stays on card 0.  A read beside decoding slots:
// card 0 keeps its own rule, any other card asks whether one of its slots is active.  And the book shelf swap
// (load_book): making another card the loaded one puts the loaded card's book on the shelf and takes the wanted
// card's off it, losslessly.  And the slot copy plan (`slot_copy_plan`): card 0 own branch, host-staged pairs,
// refused pairs, both directions.  And the stay rule (`stays_on_card0`): a read sent to another card comes back to
// card 0 only when card 0's read session's book leads the chosen card's book, the idle slots, the conversation cache
// and the disk tier by MORE than the margin, and the stay margin (`stay_margin`): that margin is paid only while
// card 0 decodes.  And the beside fit size (`beside_fit_tokens`): min(floor, cap, n rounded up to 256), never below
// 256.  And the beside read's card rules (A8b): card 0's pre-drain and the BYIELD park on card 0 only, and a read
// on another card serving card 0's park asks itself.  Host only.
#include "models/qwen4exp/serve/read_card.hpp"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <vector>

using basalt::models::qwen4exp::serve::beside_fit_tokens;
using basalt::models::qwen4exp::serve::beside_park_service;
using basalt::models::qwen4exp::serve::beside_predrain;
using basalt::models::qwen4exp::serve::beside_take_byield;
using basalt::models::qwen4exp::serve::defers_checkpoint;
using basalt::models::qwen4exp::serve::group_runs;
using basalt::models::qwen4exp::serve::lend_cpu_pool;
using basalt::models::qwen4exp::serve::load_book;
using basalt::models::qwen4exp::serve::read_beside_for;
using basalt::models::qwen4exp::serve::read_cap_for;
using basalt::models::qwen4exp::serve::read_card_for;
using basalt::models::qwen4exp::serve::read_form_for;
using basalt::models::qwen4exp::serve::read_loan_first;
using basalt::models::qwen4exp::serve::ReadForm;
using basalt::models::qwen4exp::serve::SlotCopy;
using basalt::models::qwen4exp::serve::slot_copy_plan;
using basalt::models::qwen4exp::serve::slot_scan_needed;
using basalt::models::qwen4exp::serve::stay_margin;
using basalt::models::qwen4exp::serve::stays_on_card0;
using basalt::models::qwen4exp::serve::tail_experts;
using basalt::models::qwen4exp::serve::tail_overlap;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    for (const int slot_card : {-2, -1, 0, 1, 2, 3}) {
        for (int bits = 0; bits < 8; ++bits) {
            const bool enabled = (bits & 1) != 0;
            const bool card_ready = (bits & 2) != 0;
            const bool card_has_active_slot = (bits & 4) != 0;
            const int want = (slot_card >= 1 && enabled && card_ready && !card_has_active_slot) ? slot_card : 0;
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "slot_card %d, enabled %d, ready %d, active slot %d -> read on card %d", slot_card,
                          enabled ? 1 : 0, card_ready ? 1 : 0, card_has_active_slot ? 1 : 0, want);
            check(read_card_for(slot_card, enabled, card_ready, card_has_active_slot, true, false, false, false) ==
                      want,
                  msg);
        }
    }
    // the admission conditions (A7a step 1): with the four card conditions permissive (enabled, ready, slot 1, no
    // active slot) each one alone keeps the read on card 0, all permissive reads it on the slot's card, and with no
    // slot at all (slot_card -1) even everything permissive stays on card 0
    {
        struct Row {
            bool copy_admission, has_image, slots_on_command_thread, split_read;
            int slot_card;
            int want;
            const char* why;
        };
        const Row rows[] = {
            {false, false, false, false, 1, 0, "copy_admission false: not the pool's copy admission"},
            {true, true, false, false, 1, 0, "has_image: picture rows reach only card 0's Prefill"},
            {true, false, true, false, 1, 0, "slots_on_command_thread: the read would stop the thread's slots"},
            {true, false, false, true, 1, 0, "split_read: the head stage of a split read is card 0's Prefill"},
            {true, false, false, false, 1, 1, "all four permissive: the slot's own card reads it"},
            {true, false, false, false, -1, 0, "no slot (-1), all four permissive: still card 0"},
        };
        for (const Row& r : rows) {   // r binds to the array element: no copy, no temporary
            char msg[160];
            std::snprintf(msg, sizeof(msg), "slot_card %d, copy_admission %d, has_image %d, cmd thread %d, "
                                            "split %d: %s",
                          r.slot_card, r.copy_admission ? 1 : 0, r.has_image ? 1 : 0, r.slots_on_command_thread ? 1 : 0,
                          r.split_read ? 1 : 0, r.why);
            check(read_card_for(r.slot_card, true, true, false, r.copy_admission, r.has_image,
                                r.slots_on_command_thread, r.split_read) == r.want,
                  msg);
        }
    }
    // A8c beside pick: an active slot is refused unless card1_beside is on AND its own buffers fit; every other
    // condition stays exactly as strong as it was for a card without an active slot
    {
        struct BesideRow {
            int slot_card;
            bool enabled, card_ready, card_has_active_slot, copy_admission, has_image;
            bool slots_on_command_thread, split_read, beside_enabled, beside_fits;
            int want;
            const char* why;
        };
        const BesideRow rows[] = {
            {1, true, true, true, true, false, false, false, true, true, 1,
             "active card-1 slot, beside on, fits: card 1 reads it"},
            {2, true, true, true, true, false, false, false, true, true, 2,
             "active card-2 slot, beside on, fits: that card reads it"},
            {1, true, true, true, true, false, false, false, false, true, 0,
             "active card-1 slot, beside off: card 0 reads it"},
            {1, true, true, true, true, false, false, false, true, false, 0,
             "active card-1 slot, beside on, no fit: card 0 reads it"},
            {1, true, true, false, true, false, false, false, false, false, 1,
             "inactive card-1 slot, beside off: unchanged card-1 read"},
            {1, true, true, false, true, false, false, false, true, false, 1,
             "inactive card-1 slot, beside on, no fit: still card 1 reads it (the fit only prices an ACTIVE slot)"},
            {1, false, true, false, true, false, false, false, true, true, 0,
             "card1_reads off: card 0 reads it even beside with fit"},
            {1, true, false, false, true, false, false, false, true, true, 0,
             "read card absent: card 0 reads it even beside with fit"},
            {1, true, true, true, false, false, false, false, true, true, 0,
             "not copy admission: card 0 reads it even beside with fit"},
            {1, true, true, true, true, true, false, false, true, true, 0,
             "images: card 0 reads it even beside with fit"},
            {1, true, true, true, true, false, true, false, true, true, 0,
             "slots on command thread: card 0 reads it even beside with fit"},
            {1, true, true, true, true, false, false, true, true, true, 0,
             "split read: card 0 reads it even beside with fit"},
            {0, true, true, true, true, false, false, false, true, true, 0,
             "slot already on card 0: card 0 reads it beside or not"},
            {-1, true, true, false, true, false, false, false, true, true, 0,
             "no slot (-1): card 0 reads it beside or not"},
        };
        for (const BesideRow& r : rows) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "slot_card %d, active %d, beside %d, fit %d -> %d: %s", r.slot_card,
                          r.card_has_active_slot ? 1 : 0, r.beside_enabled ? 1 : 0, r.beside_fits ? 1 : 0, r.want,
                          r.why);
            check(read_card_for(r.slot_card, r.enabled, r.card_ready, r.card_has_active_slot, r.copy_admission,
                                 r.has_image, r.slots_on_command_thread, r.split_read, r.beside_enabled,
                                 r.beside_fits) == r.want,
                  msg);
        }
    }
    // ---- beside_fit_tokens (A8c): the chunk the pick prices - min(floor, cap, n rounded up to 256), never below
    // 256 (lend's own floor, prompt.cpp:254)
    {
        const int64_t big_cap = (int64_t) 1 << 40;
        const struct { int64_t n, floor, cap, want; const char* why; } rows[] = {
            {0, 4096, big_cap, 256, "n 0: priced at 256, lend's floor, not 0"},
            {1, 4096, big_cap, 256, "n 1: rounds up to the 256 grid"},
            {256, 4096, big_cap, 256, "n 256: already on the grid"},
            {257, 4096, big_cap, 512, "n 257: rounds up to 512"},
            {4096, 4096, big_cap, 4096, "n 4096: the floor itself"},
            {5000, 4096, big_cap, 4096, "n 5000: the floor caps it below the rounded 5120"},
            {5000, 4096, 2048, 2048, "n 5000, cap 2048: the read cap cuts under the floor"},
            {5000, 4096, 100, 256, "cap 100: still never below 256"},
        };
        for (const auto& t : rows) {
            char msg[200];
            std::snprintf(msg, sizeof(msg), "beside_fit_tokens(%lld, floor %lld, cap %lld) -> %lld: %s",
                          (long long) t.n, (long long) t.floor, (long long) t.cap, (long long) t.want, t.why);
            check(beside_fit_tokens(t.n, t.floor, t.cap) == t.want, msg);
        }
    }
    // ---- read_cap_for (PC): card 0 follows its run-time cap; card >= 1 follows the cap fixed for that read card
    // (m1: a helper returning card 0's cap for card 1 fails these rows)
    {
        const struct { int card; int64_t card0_cap, card_fixed_cap, want; const char* why; } rows[] = {
            {0, 4096, 8192, 4096, "card 0 follows the run-time cap"},
            {0, 8192, 4096, 8192, "card 0 follows a changed run-time cap"},
            {1, 1024, 8192, 8192, "card 1 does not follow card 0's cap"},
            {2, 32768, 16384, 16384, "card 2 keeps its own fixed cap"},
            {1, 0, 256, 256, "card 1 survives a zero run-time cap"},
        };
        for (const auto& t : rows) {
            char msg[180];
            std::snprintf(msg, sizeof(msg), "read_cap_for(%d, card0 %lld, fixed %lld) -> %lld: %s", t.card,
                          (long long) t.card0_cap, (long long) t.card_fixed_cap, (long long) t.want, t.why);
            check(read_cap_for(t.card, t.card0_cap, t.card_fixed_cap) == t.want, msg);
        }
    }
    // the beside rule: card 0 answers with its own rule for both values of `card_active`; cards 1 and 2 answer with
    // `card_active` for both values of `card0_rule`
    for (const bool card0_rule : {false, true}) {
        for (const bool card_active : {false, true}) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "card 0, card0_rule %d, card_active %d -> %d", card0_rule ? 1 : 0,
                          card_active ? 1 : 0, card0_rule ? 1 : 0);
            check(read_beside_for(0, card0_rule, card_active) == card0_rule, msg);
        }
    }
    for (const int card : {1, 2}) {
        for (const bool card0_rule : {false, true}) {
            for (const bool card_active : {false, true}) {
                char msg[160];
                std::snprintf(msg, sizeof(msg), "card %d, card0_rule %d, card_active %d -> %d", card,
                              card0_rule ? 1 : 0, card_active ? 1 : 0, card_active ? 1 : 0);
                check(read_beside_for(card, card0_rule, card_active) == card_active, msg);
            }
        }
    }
    // ---- read_form_for: c334eaf2's pure layout rule - alone_loan not beside; beside_own_arena beside with room;
    // beside with no room card 0 may fall through to a loan only when allowed, card 1 refuses.  All card 0/1 combos.
    {
        const auto name = [](ReadForm f) {
            return f == ReadForm::alone_loan
                       ? "alone_loan"
                       : f == ReadForm::beside_own_arena ? "beside_own_arena" : "refuse";
        };
        const struct { int card; bool beside, arena_fits, loan_allowed_beside; ReadForm want; } rows[] = {
            {0, false, false, false, ReadForm::alone_loan},
            {0, false, false, true, ReadForm::alone_loan},
            {0, false, true, false, ReadForm::alone_loan},
            {0, false, true, true, ReadForm::alone_loan},
            {0, true, false, false, ReadForm::refuse},
            {0, true, false, true, ReadForm::alone_loan},
            {0, true, true, false, ReadForm::beside_own_arena},
            {0, true, true, true, ReadForm::beside_own_arena},
            {1, false, false, false, ReadForm::alone_loan},
            {1, false, false, true, ReadForm::alone_loan},
            {1, false, true, false, ReadForm::alone_loan},
            {1, false, true, true, ReadForm::alone_loan},
            {1, true, false, false, ReadForm::refuse},
            {1, true, false, true, ReadForm::refuse},
            {1, true, true, false, ReadForm::beside_own_arena},
            {1, true, true, true, ReadForm::beside_own_arena},
        };
        for (const auto& t : rows) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "read_form_for(%d, beside %d, fit %d, loan %d) -> %s", t.card,
                          t.beside ? 1 : 0, t.arena_fits ? 1 : 0, t.loan_allowed_beside ? 1 : 0, name(t.want));
            check(read_form_for(t.card, t.beside, t.arena_fits, t.loan_allowed_beside) == t.want, msg);
        }
    }
    // ---- load_book: the read cards' conversation books, one per card on a shelf, `current` the loaded card's
    struct ToyBook { std::vector<int> ids; bool ok = false; };
    const auto book = [](std::initializer_list<int> ids, bool ok) { return ToyBook{std::vector<int>(ids), ok}; };
    const auto is_book = [](const ToyBook& b, std::initializer_list<int> ids, bool ok) {
        return b.ids == std::vector<int>(ids) && b.ok == ok;
    };
    const auto empty_book = [](const ToyBook& b) { return b.ids.empty() && !b.ok; };
    // t1: `want` already loaded changes nothing
    {
        std::vector<ToyBook> shelf(3);
        int loaded = 0;
        ToyBook current = book({1, 2, 3}, true);
        load_book(shelf, loaded, 0, current);
        check(is_book(current, {1, 2, 3}, true), "t1 current unchanged when want == loaded");
        check(empty_book(shelf[0]) && empty_book(shelf[1]) && empty_book(shelf[2]), "t1 shelf untouched");
        check(loaded == 0, "t1 loaded still 0");
    }
    // t2: card A loaded, card B's book waits on the shelf: load B
    std::vector<ToyBook> shelf(3);
    int loaded = 0;
    ToyBook current = book({1}, false);   // A
    shelf[1] = book({2}, true);           // B
    load_book(shelf, loaded, 1, current);
    check(is_book(current, {2}, true), "t2 current is B");
    check(is_book(shelf[0], {1}, false), "t2 shelf[0] is A");
    check(empty_book(shelf[1]), "t2 shelf[1] left an empty default book");
    check(loaded == 1, "t2 loaded is 1");
    // t3: load A back: a round trip loses nothing
    load_book(shelf, loaded, 0, current);
    check(is_book(current, {1}, false), "t3 current is A again");
    check(is_book(shelf[1], {2}, true), "t3 shelf[1] is B");
    check(empty_book(shelf[0]), "t3 shelf[0] left empty");
    check(loaded == 0, "t3 loaded is 0");
    // t4: 0 -> 1 -> 2 -> 0 with three different books, one of them changed while loaded: every book ends where it
    // started, changed and all
    {
        std::vector<ToyBook> sh(3);
        int ld = 0;
        ToyBook cur = book({5}, true);            // card 0's book
        sh[1] = book({7}, false);                 // card 1's book
        sh[2] = book({9}, true);                  // card 2's book
        load_book(sh, ld, 1, cur);
        check(ld == 1 && is_book(cur, {7}, false), "t4 card 1 loaded, its book current");
        check(is_book(sh[0], {5}, true), "t4 card 0's book on the shelf");
        cur.ids.push_back(8);                     // changed while card 1 is loaded
        load_book(sh, ld, 2, cur);
        check(ld == 2 && is_book(sh[1], {7, 8}, false), "t4 the change stays on the shelf");
        check(is_book(cur, {9}, true), "t4 card 2's book current");
        load_book(sh, ld, 0, cur);
        check(ld == 0 && is_book(cur, {5}, true), "t4 card 0's book back unchanged");
        check(is_book(sh[2], {9}, true), "t4 card 2's book back on its place");
        load_book(sh, ld, 1, cur);
        check(is_book(cur, {7, 8}, false), "t4 card 1's book keeps the change when loaded again");
    }
    // ---- read_loan_first: the slot a read's loan of `need` starts at in a cache of `slots` (the cache's tail),
    // -1 when it cannot lend; the floor left in the cache is the default 128 unless the call names one
    {
        const auto loan = [](int64_t slots, int64_t need, int32_t want) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "read_loan_first(%lld, %lld) -> %d", (long long) slots, (long long) need,
                          want);
            check(read_loan_first(slots, need) == want, msg);
        };
        loan(4000, 1000, 3000);   // the loan is the tail of the 4000-slot cache
        loan(4000, 0, -1);        // nothing needed: no loan
        loan(4000, -5, -1);       // a negative need is nothing needed too
        loan(1128, 1000, 128);    // exactly at the floor: 128 slots stay behind
        loan(1127, 1000, -1);     // one slot under the floor: no loan
        loan(5000, 1000, 4000);   // the same need out of a bigger cache starts at a different slot
        loan(1100, 1000, -1);     // the default floor: only 100 would be left
        const auto loan_fl = [](int64_t slots, int64_t need, int64_t floor_slots, int32_t want) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "read_loan_first(%lld, %lld, %lld) -> %d", (long long) slots,
                          (long long) need, (long long) floor_slots, want);
            check(read_loan_first(slots, need, floor_slots) == want, msg);
        };
        loan_fl(1100, 1000, 100, 100);   // the floor as an argument
        loan_fl(1099, 1000, 100, -1);
    }
    // ---- tail_experts: the experts a loan from slot `first` takes out of a cache: the residency indices (slot
    // `first` or later, negatives: not held) ascending
    {
        const std::vector<int32_t> res = {5, -1, 9, 10, 2, 12};
        const auto te = [&](int32_t first, std::initializer_list<int32_t> want) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "tail_experts(res, %d) -> %zu experts", first, want.size());
            check(tail_experts(res, first) == std::vector<int32_t>(want), msg);
        };
        te(9, {2, 3, 5});       // slots 9 and 10 and 12 wait at indices 2, 3 and 5
        te(10, {3, 5});
        te(13, {});             // nothing held that late
        te(-1, {});             // no loan at all: NOT every expert
        te(0, {0, 2, 3, 4, 5}); // every held expert, the -1 entry never listed
        // an entry that holds slot 0 is taken by a loan from slot 0 (a residency value of 0 is held, not "absent")
        const std::vector<int32_t> res0 = {0, -1, 3};
        char m0[160];
        std::snprintf(m0, sizeof m0, "tail_experts({0, -1, 3}, 0) -> 2 experts (slot 0 is held)");
        check(tail_experts(res0, 0) == std::vector<int32_t>({0, 2}), m0);
    }
    // ---- tail_overlap: how two ascending taken-out lists overlap (the two cards' loans at the start of a read)
    {
        const auto ov = [](std::initializer_list<int32_t> a, std::initializer_list<int32_t> b, int64_t ea, int64_t eb,
                           int64_t eboth) {
            const auto o = tail_overlap(std::vector<int32_t>(a), std::vector<int32_t>(b));
            char msg[160];
            std::snprintf(msg, sizeof(msg), "tail_overlap(%zu, %zu) -> a %lld, b %lld, both %lld", a.size(), b.size(),
                          (long long) ea, (long long) eb, (long long) eboth);
            check(o.a == ea && o.b == eb && o.both == eboth, msg);
        };
        ov({1, 3, 5, 7}, {3, 4, 7, 9}, 4, 4, 2);   // 3 and 7 are in both
        ov({}, {1}, 0, 1, 0);                      // one empty list
        ov({2, 4, 6}, {2, 4, 6}, 3, 3, 3);         // identical lists of 3
        ov({1, 2}, {3, 4}, 2, 2, 0);               // disjoint
        ov({1}, {}, 1, 0, 0);                      // the other side empty
        ov({1, 2, 3, 9}, {2, 9}, 4, 2, 2);         // unequal lengths: a leftover tail on the longer list
    }
    // ---- defers_checkpoint: all eight combinations; true only for (asked, no split, has buffer)
    for (int bits = 0; bits < 8; ++bits) {
        const bool asked = (bits & 1) != 0;
        const bool no_stages = (bits & 2) != 0;
        const bool has_deferral = (bits & 4) != 0;
        const bool want = bits == 7;   // independent oracle: true only for (asked, no split, has buffer)
        char msg[160];
        std::snprintf(msg, sizeof(msg), "defers_checkpoint(%d, %d, %d) -> %d", asked ? 1 : 0, no_stages ? 1 : 0,
                      has_deferral ? 1 : 0, want ? 1 : 0);
        check(defers_checkpoint(asked, no_stages, has_deferral) == want, msg);
    }
    // ---- slot_copy_plan: how a slot copy runs between the read session's card and the slot's card: card 0 <->
    // card 0 is card 0's own branch, card 0 <-> another card and a card with itself are staged through host
    // images, and a card 0 slot taken INTO a read on another card is staged too (from-slot only); every other
    // pair is refused.  One row per direction: the card 0 slot / other-card read pair answers per direction.
    {
        const auto name = [](SlotCopy p) {
            return p == SlotCopy::card0_direct ? "card0_direct" : p == SlotCopy::staged ? "staged" : "refuse";
        };
        const struct { int read_card, slot_card; bool to_slot; SlotCopy want; } cases[] = {
            {0, 0, true, SlotCopy::card0_direct},
            {0, 0, false, SlotCopy::card0_direct},
            {0, 1, true, SlotCopy::staged},
            {0, 1, false, SlotCopy::staged},
            {0, 2, true, SlotCopy::staged},
            {0, 2, false, SlotCopy::staged},
            {1, 1, true, SlotCopy::staged},    // the same card other than 0: staged on that one card
            {1, 1, false, SlotCopy::staged},
            {2, 2, true, SlotCopy::staged},
            {2, 2, false, SlotCopy::staged},
            {1, 0, false, SlotCopy::staged},   // a card 0 slot taken into a card 1 read: staged under card 0's hold
            {2, 0, false, SlotCopy::staged},
            {1, 0, true, SlotCopy::refuse},    // a card 1 read never fills a card 0 slot: it runs on the slot's card
            {2, 0, true, SlotCopy::refuse},
            {1, 2, true, SlotCopy::refuse},    // never a third card
            {1, 2, false, SlotCopy::refuse},
            {2, 1, true, SlotCopy::refuse},
            {2, 1, false, SlotCopy::refuse},
            {-1, 0, true, SlotCopy::refuse},   // no read card
            {-1, 0, false, SlotCopy::refuse},
            {0, -1, true, SlotCopy::refuse},   // no slot
            {0, -1, false, SlotCopy::refuse},
            {-1, -1, true, SlotCopy::refuse},  // both missing: equal, so only the guard's negatives refuse this pair
            {-1, -1, false, SlotCopy::refuse},
        };
        for (const auto& t : cases) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "slot_copy_plan(%d, %d, to_slot %d) -> %s", t.read_card, t.slot_card,
                          t.to_slot ? 1 : 0, name(t.want));
            check(slot_copy_plan(t.read_card, t.slot_card, t.to_slot) == t.want, msg);
        }
    }
    // ---- group_runs: the card-1 read steps are whole chunks of the Prefill's own chunk grid
    {
        const struct { std::vector<int64_t> chunks; int64_t step; std::vector<int64_t> want; } rows[] = {
            {{7168, 7168, 7168, 7168, 7168, 7168, 848}, 8192, {14336, 14336, 14336, 848}},
            {{16384, 16896, 16720}, 8192, {16384, 16896, 16720}},
            {{16384, 16896, 16720}, 32768, {33280, 16720}},
            {{16384, 16896, 16720}, 1, {16384, 16896, 16720}},
            {{}, 8192, {}},
        };
        for (const auto& t : rows) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "group_runs(%zu chunks, step %lld) -> %zu runs", t.chunks.size(),
                          (long long) t.step, t.want.size());
            check(group_runs(t.chunks, t.step) == t.want, msg);
        }
        const auto boundaries = [](const std::vector<int64_t>& runs, const std::vector<int64_t>& chunks) {
            int64_t chunk_sum = 0;
            for (const int64_t c : chunks) chunk_sum += c;
            std::vector<int64_t> valid;
            int64_t at = 0;
            for (const int64_t c : chunks) valid.push_back(at += c);
            int64_t run_sum = 0;
            for (const int64_t r : runs) {
                run_sum += r;
                if (std::find(valid.begin(), valid.end(), run_sum) == valid.end()) return false;
            }
            return run_sum == chunk_sum;
        };
        for (const auto& t : rows) {
            const auto runs = group_runs(t.chunks, t.step);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "group_runs(%zu chunks, step %lld) preserves chunk boundaries",
                          t.chunks.size(), (long long) t.step);
            check(boundaries(runs, t.chunks), msg);
        }
        const std::vector<int64_t> odd = {700, 700, 3, 4000, 1};
        for (const int64_t step : {1, 500, 1000, 4000, 9999}) {
            const auto runs = group_runs(odd, step);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "group_runs(odd, step %lld) preserves chunk boundaries",
                          (long long) step);
            check(boundaries(runs, odd), msg);
        }
    }
    // ---- lend_cpu_pool: all eight combinations; a card-1 read lends only while card 0 has no active slot
    {
        const struct { bool base_ok; int read_card; bool card0_slot_active; bool want; } rows[] = {
            {false, 0, false, false},
            {false, 0, true, false},
            {false, 1, false, false},
            {false, 1, true, false},
            {true, 0, false, true},
            {true, 0, true, true},
            {true, 1, false, true},
            {true, 1, true, false},
        };
        for (const auto& t : rows) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "lend_cpu_pool(%d, %d, %d) -> %d", t.base_ok ? 1 : 0, t.read_card,
                          t.card0_slot_active ? 1 : 0, t.want ? 1 : 0);
            check(lend_cpu_pool(t.base_ok, t.read_card, t.card0_slot_active) == t.want, msg);
        }
    }
    // ---- stay_margin (A7f): the margin is the price of reading beside card 0's decode: paid in full while card 0
    // decodes, 0 while it is idle (then a lead of even one token is worth taking back on card 0)
    check(stay_margin(true, 1024) == 1024, "stay_margin(true, 1024) == 1024 (card 0 decodes: margin paid)");
    check(stay_margin(false, 1024) == 0, "stay_margin(false, 1024) == 0 (card 0 idle: nothing to avoid)");
    // ---- stays_on_card0: a read sent to another card comes back only when card 0's book leads EVERY other source
    // by MORE than `margin` (a tie or a lead within the margin stays; the idle slots, the conversation cache and
    // the disk tier compete; an empty card 0 book never keeps anything)
    {
        const struct { int64_t c0, c1, slots, cache, disk, margin; bool want; } rows[] = {
            // margin 0 keeps the A7d rows' exact meaning (A7e Part 1 added the parameter)
            {0, 0, 0, 0, 0, 0, false},
            {5000, 0, 0, 0, 0, 0, true},
            {5000, 5000, 0, 0, 0, 0, false},      // tie with the chosen card's book: it stays
            {5000, 0, 6000, 0, 0, 0, false},      // a longer idle slot beats the book
            {5000, 0, 0, 6000, 0, 0, false},      // a longer cache entry beats the book
            {5000, 0, 0, 0, 6000, 0, false},      // a longer disk entry beats the book
            {5000, 0, 0, 0, 4999, 0, true},       // longer than the disk entry, by one token
            {5000, 4000, 4999, 4999, 4999, 0, true},  // longer than every other source, by one token
            // the ties pin (A7e nit N4, review A7d-r3): card 0's book matching ONE competing source is still a tie -
            // the rule asks for a STRICT lead over every source, so matching any single one must not keep the read
            {5000, 0, 5000, 0, 0, 0, false},      // tie with the idle slots
            {5000, 0, 0, 5000, 0, 0, false},      // tie with the cache
            {5000, 0, 0, 0, 5000, 0, false},      // tie with the disk tier
            {5000, 0, 5000, 5000, 5000, 0, false},  // tied with every source at once
            // the margin pins (A7e Part 1): other sources' best 5000, margin 1024 - a lead within the margin stays
            {6023, 0, 0, 5000, 0, 1024, false},   // +1023: inside the margin
            {6024, 0, 0, 5000, 0, 1024, false},   // +1024: AT the margin, still no stay
            {6025, 0, 0, 5000, 0, 1024, true},    // +1025: beyond it, the read comes back
            {5000, 0, 0, 4998, 0, 1024, false},   // the GPU check's case: cache 2 tokens under the book
            {5001, 0, 0, 5000, 0, 0, true},       // a margin that is NOT the default still applies (m3 pins this:
                                                  // a constant margin inside stays_on_card0 flips this row)
            // the card0_book > 0 guard pinned: token counts are never negative in the engine, but without the guard
            // this row would answer 0 > -1 = true for an EMPTY card 0 book
            {0, -1, -1, -1, -1, 0, false},
            // the percard-g1 S1 case (A7f): a 1000-token conversation in card 0's book, nothing anywhere else.
            // Card 0 idle: stay_margin gives 0, the whole 1000-token lead is kept on card 0 (the reuse is free).
            // Card 0 decoding: the lead is inside the margin, so the read goes to the other card as A7e had it.
            {1000, 0, 0, 0, 0, stay_margin(false, 1024), true},
            {1000, 0, 0, 0, 0, stay_margin(true, 1024), false},
        };
        for (const auto& t : rows) {
            char msg[200];
            std::snprintf(msg, sizeof(msg), "stays_on_card0(%lld, %lld, %lld, %lld, %lld, %lld) -> %d",
                          (long long) t.c0, (long long) t.c1, (long long) t.slots, (long long) t.cache,
                          (long long) t.disk, (long long) t.margin, t.want ? 1 : 0);
            check(stays_on_card0(t.c0, t.c1, t.slots, t.cache, t.disk, t.margin) == t.want, msg);
        }
    }
    // ---- slot_scan_needed: is the pick's held slot scan (and with it card 0's other_card_holds wait) worth
    // taking (A7e r2 S1)? Card 0's book must beat the sources that need NO hold by more than the margin with the
    // slot count 0; monotone in the scanned count, so a false here is false for every slot the scan could find
    {
        const struct { int64_t c0, c1, cache, disk, margin; bool want; } rows[] = {
            {0, 0, 0, 0, 0, false},               // an empty card 0 book never scans (the > 0 guard)
            {0, 5000, 5000, 5000, 1024, false},   // a new conversation while card 0 decodes: no wait at all
            {6024, 0, 5000, 0, 1024, false},      // a lead AT the margin: within it, no scan
            {6024, 5990, 0, 5990, 1024, false},   // a lead of 34 over the best hold-free source: inside the margin
            {6025, 0, 5000, 0, 1024, true},       // a lead beyond the margin: the scan is taken
            {5001, 0, 5000, 0, 0, true},          // margin 0: a one-token lead scans
            {5000, 5000, 0, 0, 0, false},         // a tie with card 1's book never scans
            // the percard-g1 S1 case (A7f r2): the same 1000-token card 0 book, nothing else - card 0 idle opens the
            // scan for a margin-0 lead, card 0 decoding keeps the gate closed inside the margin (the gate side of the
            // stays_on_card0 rows above, so an idle card 0 also takes the other_card_holds wait it used to skip)
            {1000, 0, 0, 0, stay_margin(false, 1024), true},
            {1000, 0, 0, 0, stay_margin(true, 1024), false},
        };
        for (const auto& t : rows) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "slot_scan_needed(%lld, %lld, %lld, %lld, %lld) -> %d",
                          (long long) t.c0, (long long) t.c1, (long long) t.cache, (long long) t.disk,
                          (long long) t.margin, t.want ? 1 : 0);
            check(slot_scan_needed(t.c0, t.c1, t.cache, t.disk, t.margin) == t.want, msg);
        }
    }
    // ---- the beside read's three card rules (A8b): the pre-drain and the BYIELD park are card 0's, the park
    // service of card 0's asks is what a read on ANOTHER card must do itself; cards -2, -1 and 2 answer with the
    // same rule as card 1 (only card 0 is card 0)
    for (const int card : {-2, -1, 0, 1, 2}) {
        const bool want0 = card == 0;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "beside_predrain(%d) -> %d", card, want0 ? 1 : 0);
        check(beside_predrain(card) == want0, msg);
        std::snprintf(msg, sizeof(msg), "beside_park_service(%d) -> %d", card, want0 ? 0 : 1);
        check(beside_park_service(card) == !want0, msg);
        std::snprintf(msg, sizeof(msg), "beside_take_byield(%d) -> %d", card, want0 ? 1 : 0);
        check(beside_take_byield(card) == want0, msg);
    }
    return failures == 0 ? 0 : 1;
}
