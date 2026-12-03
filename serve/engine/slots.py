"""First-come admission to the batch slots, with bounded overtaking."""
from __future__ import annotations

import itertools

OVERTAKE_MAX = 4        # times a waiting request may be passed by later ones before it must go next


class Waiter:
    __slots__ = ("ticket", "skipped", "parked")

    def __init__(self, ticket: int):
        # `parked`: a request excluded from every slot that is free right now. It keeps its place in the queue (and its
        # overtake budget) so it is served in order once a slot it can use frees, but does not hold the head.
        self.ticket, self.skipped, self.parked = ticket, 0, False


class AdmissionQueue:
    """Requests waiting for a free slot, oldest first. The oldest takes the next free slot; a later one may go
    first only when `hit` says its prompt resumes a slot's held prefix, and not past the oldest's overtake budget.
    All calls are made under the caller's lock."""

    def __init__(self, overtake_max: int = OVERTAKE_MAX):
        self.overtake_max, self.waiters, self._tickets = overtake_max, [], itertools.count()

    def join(self) -> Waiter:
        w = Waiter(next(self._tickets))
        self.waiters.append(w)
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, hit: bool = False) -> bool:
        """Whether `w` may take a free slot now. The head is the FIRST NON-PARKED waiter: a parked waiter (a request
        excluded from every slot that is free right now) keeps its place in the queue but does not block the ones
        behind it, so it is served in order the moment a card it can use frees instead of starving at the tail.
        Among non-parked waiters FIFO is unchanged. A granted overtake is charged to that head."""
        head = next((x for x in self.waiters if not x.parked), w)
        if w is head:
            return True
        if hit and head.skipped < self.overtake_max:
            head.skipped += 1
            return True
        return False

    def __len__(self) -> int:
        return len(self.waiters)
