// tests/models/qwen4exp/serve/read_card_test.cpp - the pure read-card pick and the beside rule (read_card.hpp): a
// prompt is read on the slot's own card only when the feature is enabled, that card's read side is built and no slot
// of it decodes; every other combination stays on card 0.  A read beside decoding slots: card 0 keeps its own rule,
// any other card asks whether one of its slots is active.  And the book shelf swap (load_book): making another card
// the loaded one puts the loaded card's book on the shelf and takes the wanted card's off it, losslessly.  Host only.
#include "models/qwen4exp/serve/read_card.hpp"

#include <cstdio>
#include <initializer_list>
#include <vector>

using basalt::models::qwen4exp::serve::load_book;
using basalt::models::qwen4exp::serve::read_beside_for;
using basalt::models::qwen4exp::serve::read_card_for;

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
            check(read_card_for(slot_card, enabled, card_ready, card_has_active_slot) == want, msg);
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
    return failures == 0 ? 0 : 1;
}
