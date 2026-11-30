// src/program/serve/read_done.hpp - the pure rule behind DONE's last field (request_finish.cpp): the index of the
// card that ran this request's prompt read, so the server can sum prompt reads per card.  Header-only and
// side-effect free, so tests/program/read_done_test.cpp runs it on the CPU.
#pragma once

namespace basalt::program::serve {

/// DONE's read-card field.  The card index (0, 1, ...) when this request read at least one prompt token
/// (read_n > 0); -1 when it read none (everything reused, or it ended before reading).  The card is the one that
/// owns the read: a layer split's read runs across its stage cards and still counts as its main card, 0.  -2
/// ("more than one card owns the read") is reserved and never emitted.
inline int done_read_card(long long read_n, int card) { return read_n > 0 ? card : -1; }

}  // namespace basalt::program::serve
