// src/models/qwen4exp/serve/read_card.hpp - which card a request's prompt is read on.  Pure: serve/qfn_restore.cpp
// hands it what the request knows (the card its slot is on) and what the runtime knows about that card, and the
// request takes its read side from the answer.  Card 0 does every read today; a later step lets a card-1 slot's
// prompt be read on card 1, and this is the single place that decides.
#pragma once

#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// Which card reads the prompt of a request admitted to a slot on card `slot_card` (-1: no slot, a plain GEN).
/// Card 0 unless ALL of: the per-card reads are enabled, the slot is on another card (slot_card >= 1), that card's
/// read side is built (`card_ready`), and no slot of that card is decoding (`card_has_active_slot` false).
/// Why each condition:
/// - `enabled` is the `card1_reads` experiment flag: with it off the engine reads every prompt on card 0 exactly as
///   it does today, so the feature stays switchable without a rebuild.
/// - `slot_card >= 1`: a plain GEN has no slot (-1, no card at all) and a slot already on card 0 belongs there; a
///   negative `slot_card` must never be returned.
/// - `card_ready`: a read can only run on a card whose read side (its `ReadCard` entry) exists; until a replica
///   card's read side is built only card 0 has one.
/// - `card_has_active_slot`: a read on a card whose slot decodes would take that card's experts out of VRAM beside
///   the decode, so such a read stays on card 0 for now.
inline int read_card_for(int slot_card, bool enabled, bool card_ready, bool card_has_active_slot) {
    if (enabled && slot_card >= 1 && card_ready && !card_has_active_slot) return slot_card;
    return 0;
}

/// Does a slot decode on the card a prompt is read on (so the read shares that card)?  Card 0 keeps its own rule
/// (`card0_rule`: Runtime::reads_beside_decoding(), which also counts slots this thread runs windows for); any
/// other card: one of ITS slots is active (`card_active`).  A card 1 read never counts card 0's slots: they
/// decode on another card.
inline bool read_beside_for(int card, bool card0_rule, bool card_active) {
    return card == 0 ? card0_rule : card_active;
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

}  // namespace basalt::models::qwen4exp::serve
