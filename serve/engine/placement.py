"""The pool's placement rules: which free batch slot takes the next prompt, keyed by PHYSICAL GPU.

One pure function: `place` reads the per-GPU load handed to it and never changes it, knows no engine object and
no fixed card count (it iterates over what is passed in), and imports nothing from `serve.engine.process`.  The
caller (`ProcessEngine.pick_placement` today - `pick_slot` is only its slot-number wrapper for the tests - a router
over several models later) builds the candidates and the load.
The rule is the `OWNERSHIP` constant (or `place`'s `mode`).  "load_first" (the user's rule, the load decides
first): a request goes to a free GPU and takes a slot there whoever used it last - a conversation whose own GPU
is busy MOVES to a free GPU (any owner's slot may be taken), a fresh prompt goes to the GPU with the fewest busy
slots among ALL the candidates, ties going round robin; within the chosen GPU a slot of this session's or an
unowned one still comes before another session's, so ownership never changes WHICH GPU.  "owner_first" (the
earlier rule): a slot of another session is never taken while an unowned or own one exists.  Both modes keep: a
continuing conversation stays on its card while that card is free; both cards free, a fresh prompt goes round
robin; a lone session is never rotated between cards.  With ONE GPU in play every mode behaves as "owner_first".
Never borrow a GPU for the read only.

One qualifier of the rule text (g3 F3; it bites only on MORE than two GPUs): a move takes the LOWEST free GPU
even when another free GPU holds a longer start of the prompt - with two cards home is busy and the other GPU is
the only choice, so it never shows."""
from dataclasses import dataclass

# Which rule decides when load and ownership disagree (place's `mode`):
#   "load_first":  a free GPU is taken whoever owns its slots (the user's rule: a busy card sends the next
#                  request, read and decode, to the other card)
#   "owner_first": a slot of another session is never taken while an unowned or own one exists (the earlier rule)
OWNERSHIP = "load_first"


@dataclass(frozen=True)
class Candidate:
    """One free slot: its physical GPU ("the GPU of its card", not the card index), the tokens of THIS prompt's
    start it holds (`held_prefix` in pick_placement; 0: none), whether it holds some conversation (`slot_held > 0`),
    when it was last used (`slot_used`), and who owns it as the requester sees it: "mine" | "none" | "other".
    `occupied` comes from the server's own `slot_held` bookkeeping and can be one PMATCH stale (pre-existing,
    before the GPU rules): it only orders slots on one GPU, never picks a GPU."""
    slot: int
    gpu: int
    held: int
    occupied: bool
    used: float
    owner: str


@dataclass
class CardLoad:
    """The per-GPU state the rules read, one object passed in: each GPU's busy slots (every GPU of the engine has
    a key, 0 when free) and the cursor: the GPU the last fresh prompt was GIVEN (round robin; the caller advances
    it at the claim, `place` never does)."""
    busy: dict[int, int]
    cursor: int | None = None


@dataclass(frozen=True)
class Placement:
    """The chosen slot and its GPU; `move`: rule A moved the conversation off its home GPU; `fresh`: rule B
    placed it (the caller then advances the cursor when it claims the slot)."""
    slot: int
    gpu: int
    move: bool
    fresh: bool


def _longest(pool: list[Candidate]) -> Candidate:
    """The candidate holding the longest start of the prompt ("the one holding the longest start"); the first
    given on a tie, as `max` over the slot order has always picked."""
    return max(pool, key=lambda c: c.held)


def _home_or_pool(cands: list[Candidate]) -> tuple[Candidate | None, list[Candidate]]:
    """The ownership order: "this session's own free slots that hold a start of the prompt come first (the one
    holding the longest start); else the unowned free slots (the one holding the longest start, else by the fresh
    rule); else `mine or free`".  Returns (home, []) when the order lands on a slot with a held start (rule A's
    home slot), else (None, pool): the pool the fresh rule reaches - the unowned ones if any, else `mine or free`."""
    mine = [c for c in cands if c.owner == "mine"]
    held = [c for c in mine if c.held > 0]
    if held:
        return _longest(held), []
    unowned = [c for c in cands if c.owner == "none"]
    if unowned:
        top = _longest(unowned)
        if top.held > 0:
            return top, []
        return None, unowned
    pool = mine or list(cands)
    top = _longest(pool)
    if top.held > 0:
        return top, []
    return None, pool


def _slot_on_gpu(pool: list[Candidate]) -> Candidate:
    """The slot on the chosen GPU: among the allowed candidates on it, "an empty slot (holds no conversation)
    before one that holds one, then the least recently used: today's key (slot_held > 0, slot_used)"; the first
    given on a tie."""
    return min(pool, key=lambda c: (c.occupied, c.used))


def _slot_on_gpu_load(pool: list[Candidate]) -> Candidate:
    """The slot on the GPU `load_first` chose: a slot not owned by another session before one that is, then an
    empty one (holds no conversation) before one that holds one, then the least recently used; the first given
    on a tie.  Ownership only picks the slot here: it never changes WHICH GPU the load has chosen."""
    return min(pool, key=lambda c: (c.owner == "other", c.occupied, c.used))


def _move_slot_load(pool: list[Candidate]) -> Candidate:
    """A load_first move's slot: the longest held start of the prompt first, then the _slot_on_gpu_load key."""
    return min(pool, key=lambda c: (-c.held, c.owner == "other", c.occupied, c.used))


def _round_robin(tied: list[int], cursor: int | None) -> int:
    """Rule B's tie (this includes "all free"): "the first tied GPU after `cursor` in ascending GPU order,
    wrapping (with no cursor yet: the lowest)".  `tied` is ascending."""
    if cursor is None:
        return tied[0]
    return next((g for g in tied if g > cursor), tied[0])


def place(cands: list[Candidate], load: CardLoad, mode: str | None = None) -> Placement | None:
    """The slot for one prompt, or None when `cands` is empty.  Pure: reads `load`, never changes it.
    `mode`: "load_first" | "owner_first", `OWNERSHIP` when None; any other word raises `ValueError`.  With ONE
    GPU in play the mode makes no difference: the function behaves as "owner_first" (load cannot decide there).

    "load_first" - the load decides first, ownership only picks the slot within the chosen GPU.
    Rule A: a request continuing a held conversation (the ownership order lands on a slot with a held start, its
    home slot): home's GPU free -> the home slot, nothing moves; home's GPU busy and another GPU free -> the
    conversation MOVES to the lowest-numbered free GPU that has a free slot, ANY owner's slot may be taken, on
    that GPU the slot holding the longest start of the prompt first, then the slot key below; every GPU busy ->
    the home slot.
    Rule B: a fresh prompt (the order reaches no held start): the pool is ALL the candidates; among their GPUs
    the one with the fewest busy slots, on a tie round robin; then the slot on that GPU: a slot not owned by
    another session before one that is, then an empty one before one holding a conversation, then the least
    recently used.
    "owner_first" - the earlier rule: a slot of another session is never taken while an unowned or own one
    exists: a move goes only to an unowned slot or one of this session's (staying home when the free GPUs have
    neither), and the fresh pool is the unowned slots when there are any; the slot on the chosen GPU is the
    empty one first, then the least recently used."""
    mode = OWNERSHIP if mode is None else mode
    if mode not in ("load_first", "owner_first"):
        raise ValueError(f'unknown placement mode "{mode}": use "load_first" or "owner_first"')
    if not cands:
        return None
    if len({c.gpu for c in cands} | set(load.busy)) <= 1:
        mode = "owner_first"                # one GPU in play: load cannot decide, the answer stays as before
    slot_on_gpu = _slot_on_gpu if mode == "owner_first" else _slot_on_gpu_load
    home, pool = _home_or_pool(cands)
    if home is not None:
        if load.busy.get(home.gpu, 0) == 0:
            return Placement(home.slot, home.gpu, move=False, fresh=False)      # home's GPU free: nothing moves
        owners = ("mine", "none") if mode == "owner_first" else ("mine", "none", "other")
        allowed = [c for c in cands if c.owner in owners and load.busy.get(c.gpu, 0) == 0]
        gpus = sorted({c.gpu for c in allowed})
        if not gpus:
            return Placement(home.slot, home.gpu, move=False, fresh=False)      # no free GPU may be moved to
        on_gpu = [c for c in allowed if c.gpu == gpus[0]]
        # gpus[0]: the LOWEST free GPU takes the move even when a higher free GPU holds a longer start of the
        # prompt - invisible with two cards (home busy leaves exactly one other), a deliberate simplification
        # past two (g3 F3)
        slot = _move_slot_load(on_gpu) if mode == "load_first" else _slot_on_gpu(on_gpu)
        return Placement(slot.slot, slot.gpu, move=True, fresh=False)
    if mode == "load_first":
        pool = cands                        # the pool is ALL candidates, not the unowned ones first
    gpus = sorted({c.gpu for c in pool})
    fewest = min(load.busy.get(g, 0) for g in gpus)
    tied = [g for g in gpus if load.busy.get(g, 0) == fewest]
    gpu = _round_robin(tied, load.cursor)
    slot = slot_on_gpu([c for c in pool if c.gpu == gpu])
    return Placement(slot.slot, gpu, move=False, fresh=True)
