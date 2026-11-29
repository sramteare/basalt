// src/models/qwen4exp/serve/kv_pregrow.hpp - the elastic-KV pre-grow QfnRequest::make_room runs ahead of a prompt
// read that goes on beside card 0's decoding slots.  The read's loan blocks the elastic-KV shrink (F2), so a slot
// whose K/V runs out mid-read waits for the read instead of growing; the pre-grow backs what the read will make the
// slot need before the loan goes out, and the estimate is one decoded token per 16 prompt tokens read, rounded to
// the grow unit the round prologue uses and capped per slot.  Pure: no sessions, no clock, no logging - make_room
// (serve/qfn_restore.cpp) feeds these to kv_fit, whose fit for this never parks an idle conversation
// (kv_park_policy.hpp), and prompt_end() (serve/qfn_prompt.cpp) logs what the headroom bought when the read is over -
// a cancelled one too, where the line covers only the part of it that was read.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// The most headroom one slot is worth: 8192 cells (about 100 MiB at 12.7 KB per cell).  The ratio below is a
/// measurement of one window, and a read can out-run it by more than the formula allows; the cap is what bounds one
/// slot's ask under make_room's card 0 hold however wrong the ratio turns out.
inline constexpr int64_t kPreGrowCapCells = 8192;

/// The cells a prompt read of `tokens` is worth to the slots it reads beside: about one decoded token per 16 prompt
/// tokens read (`tokens / 16` rounded up), then up to a whole `grow` block (the unit round_prologue grows in, so the
/// pre-grow and the prologue ask in the same steps), then capped at `kPreGrowCapCells`.  The ratio is the slots'
/// decode tok/s over the beside-read's tok/s (the read's duration times the decode rate is what the slots need): the
/// GPU run behind this measured about 1/27, and a faster decode or a slower read reaches about 1/15, so 1/16 is the
/// round number in between - slack against the measurement, a little short of the fast end, which the cap bounds
/// from the other side anyway.  The cap is applied after the grow rounding, so the result stays a multiple of `grow`
/// whenever `grow` divides 8192 - which it does for the pool's grid (kKvGrowCells is 4096 with batching, and the
/// pre-grow only runs beside batch slots); on a grid that does not divide 8192 (16384, no batching) a capped ask is
/// below one block, and no longer a grid multiple: the cap is a per-slot cell ceiling, not a grid step.  No tokens to
/// read, or no grow grid, is no headroom.
inline int64_t kv_pregrow_headroom(int64_t tokens, int64_t grow) {
    if (tokens <= 0 || grow <= 0) return 0;
    const int64_t t = (tokens + 15) / 16;
    return std::min((t + grow - 1) / grow * grow, kPreGrowCapCells);
}

/// The cell count to back a slot at position `at` before such a read: what its next rounds need (`window`, the
/// prologue's two verify windows plus their slack) and the `headroom`, never past the slot's own context limit nor
/// past its session's `max_cells`.  The context cap is the pre-grow's own: kv_fit clamps `cells` to the session's
/// `max_cells` and raises it to `kv_floor` (kv.cpp:288) and knows nothing about a slot's context, so without the cap
/// here the headroom could ask a short slot's session for cells its context never reaches.  At either cap it asks for
/// the cap, where kv_fit has nothing to add: a slot near its context limit is never backed past it.
inline int64_t kv_pregrow_target(int64_t at, int64_t window, int64_t headroom, int64_t context, int64_t max_cells) {
    return std::min(std::min(at + window + headroom, context), max_cells);
}

/// How make_room reads one pre-grow fit's answer.  `Fit`: its cells are backed (or the slot was at its cap and had
/// nothing to add).  `Soft`: the expert cache's floor refused them - the one refusal of kv_fit that sets
/// `kv_short` (kv.cpp: the ask would take the cache under the slots the next prompt chunk needs).  The slot waits
/// for the read, exactly as it does without the pre-grow, so a soft refusal is the headroom's, never the
/// request's.  `Hard`: every other refusal this fit can still give (kv.cpp: the drain, the routed move the shrink
/// makes, the shrink itself, the peer take, the map).  Those say the engine is out of room, and make_room answers
/// them the way it answers its own fit's failure: the ERR line, then Flow::error, which run_requests
/// (src/program/serve/runtime.cpp:119) turns into the engine's exit 1.  So this request ends at the ERR line and the
/// engine ends with it, every slot the engine runs, and the server restarts it on the next request
/// (serve/service.py:393).  It is not declined the soft answer's way, which keeps the engine up for the next request:
/// a hard refusal fails this one with the engine.  The park and the cache's regrow are off that list on purpose: this
/// fit is `no_park`, so it never parks and `parked` stays 0, and the regrow that follows a park (kv.cpp:413) is never
/// reached.  A refusal with neither `kv_short` nor an error is hard on purpose: as round_prologue's (O) reason says,
/// no such kv_fit path exists today, and a future one must not pass as the floor.
enum class KvFitVerdict { Fit, Soft, Hard };
inline KvFitVerdict kv_pregrow_verdict(bool ok, bool kv_short) {
    return ok ? KvFitVerdict::Fit : kv_short ? KvFitVerdict::Soft : KvFitVerdict::Hard;
}

}  // namespace basalt::models::qwen4exp::serve
