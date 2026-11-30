// tests/models/qwen4exp/serve/read_card_test.cpp - the pure read-card pick and the beside rule (read_card.hpp): a
// prompt is read on the slot's own card only when the feature is enabled, that card's read side is built and no slot
// of it decodes; every other combination stays on card 0.  A read beside decoding slots: card 0 keeps its own rule,
// any other card asks whether one of its slots is active.  Host only.
#include "models/qwen4exp/serve/read_card.hpp"

#include <cstdio>
#include <initializer_list>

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
    return failures == 0 ? 0 : 1;
}
