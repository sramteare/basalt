"""A prompt a GPU card cannot hold (`context_no_room_card`) re-picks another card instead of failing with a 500.

The card-1 refusal in `make_room` (qfn_restore.cpp) prints `ERR context_no_room_card prompt=N card=C: ...`; the BGEN
loop in `ProcessEngine._generate_batched` gives the slot back, excludes that card and re-picks, waiting for a free
slot elsewhere as admission already waits for a busy server, and gives up with a 503 (`NoRoomAnyCard`) only after
`NO_ROOM_ROUNDS` passes over every card.

The requests go straight into `ProcessEngine.generate_batched` behind the fake engine of test_parallel (the same
fake-engine helpers test_pool_waiter_yield borrows), with a `--slotcards 0,1` pool so a request always takes the
batch path. The fake refuses a BGEN whose slot's card is named in the prompt (`NOROOMCARD0` / `NOROOMCARD1`) with the
coded ERR line and then idles (no DONE) - exactly the engine's card-1 refusal."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine.errors import NoRoomAnyCard
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests import test_parallel
from serve.util.text import ByteTokenizer

# The fake, plus two refusal rules, both answering a BGEN with the coded `ERR context_no_room_card ...` line the
# server re-picks on:
#  * NOROOMCARD<card>: the read (make_room) refuses - ERR before any DONE (the card-1 read refusal).
#  * NOROOMADMIT<card>: the ADMISSION copy refuses (FX5f) - ERR in place of the BADM line, after the read's DONE,
#    and the slot is not activated. It needs `--badm2` (a first-in-batch admission with no token yet).
ANCHOR = '        if bytes(int(x) & 255 for x in ids).find(b"REFUSEME") >= 0:'
BADM_ANCHOR = '            print(f"BADM {slot} {kind}", flush=True)'
FAKE_NOROOM = (test_parallel.FAKE_BATCH.replace(
    ANCHOR,
    '        if slot is not None and pool:   # a card refuses a prompt its free VRAM cannot hold (idle, no DONE)\n'
    '            _c = slotcards.split(",")[slot]\n'
    '            if bytes(int(x) & 255 for x in ids).find(b"NOROOMCARD" + _c.encode()) >= 0:\n'
    '                print(f"ERR context_no_room_card prompt={len(ids)} card={_c}: CUDA{_c} has no free VRAM",'
    ' flush=True)\n'
    '                continue\n'
    + ANCHOR).replace(
    BADM_ANCHOR,
    '            _c = slotcards.split(",")[slot]   # the copy refused for the card\'s free VRAM (FX5f): ERR in place\n'
    '            if bytes(int(x) & 255 for x in ids).find(b"NOROOMADMIT" + _c.encode()) >= 0:\n'
    '                print(f"ERR context_no_room_card prompt={len(ids)} card={_c}: CUDA{_c} has no free VRAM at the"\n'
    '                      f" admission copy", flush=True)   # the slot was never written: re-pick, do not end short\n'
    '                continue\n'
    + BADM_ANCHOR))

CARD0_BUSY = list(b"NOROOMCARD1 keep card 0 busy for the re-pick")    # refused only on card 1
BOTH_FULL = list(b"NOROOMCARD0 NOROOMCARD1 too large for any card")   # refused on every card
ADMIT_REFUSED = list(b"NOROOMADMIT1 refused at the card 1 admission copy")   # the copy, not the read, refuses on card 1
PLAIN = list(b"a plain prompt that every card can hold")              # refused nowhere


class NoRoomCard(unittest.TestCase):
    start = test_parallel.ParallelService.start        # the fake-engine helpers, not the class (its tests re-run)
    tearDown = test_parallel.ParallelService.tearDown

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(test_parallel, "FAKE_BATCH", FAKE_NOROOM)
        patcher.start()
        self.addCleanup(patcher.stop)

    def start_pool(self, badm2=False):
        """A 2-slot pool, one slot per card; card 1 is made the lower GPU so a fresh prompt is picked there first.
        `badm2`: answer the admission with BADM 2 (a first-in-batch pool copy that makes no token yet)."""
        self.start(2, slotcards="0,1", rx=True, badm2=badm2)
        self.engine.slot_gpu = [1, 0]                   # card 1 -> GPU 0: the round robin starts on card 1
        self.engine.card_load.cursor = None
        self.addCleanup(self.drop_all)

    def drop_all(self):
        with self.engine.slot_cv:
            self.engine.slot_busy[:] = [False] * self.engine.batch
            self.engine.slot_cv.notify_all()

    def gen(self, ids, max_new, name):
        """`generate_batched` in a named thread: its tokens, its errors and its cancel, like test_pool_waiter_yield."""
        got, errors, cancel = [], [], threading.Event()

        def body():
            try:
                for t in self.engine.generate_batched(ids, max_new, {}, cancel, session=name):
                    if t is not None:
                        got.append(t)
            except Exception as exc:   # noqa: BLE001 - inspected below
                errors.append(exc)

        th = threading.Thread(target=body, name=name, daemon=True)
        th.start()
        return {"thread": th, "got": got, "errors": errors, "cancel": cancel}

    def bgen_slots(self):
        """The batch slots the engine was asked to run a prompt in, in order (from the --rx log)."""
        return [int(l.split()[1]) for l in self.rx.read_text().splitlines() if l.split()[0] == "BGEN"]

    def until(self, value, what, timeout=30.0):
        end = time.time() + timeout
        while time.time() < end:
            got = value()
            if got:
                return got
            time.sleep(0.02)
        self.fail(f"no {what} in {timeout} s; rx={self.rx.read_text()}")

    def occupy(self, slot):
        with self.engine.slot_cv:
            self.engine.slot_busy[slot] = True
            self.engine.slot_cv.notify_all()

    def free(self, slot):
        with self.engine.slot_cv:
            self.engine.slot_busy[slot] = False
            self.engine.slot_cv.notify_all()

    def waiting_for_a_slot(self):
        with self.engine.slot_cv:
            return len(self.engine.admission.waiters)

    def parked_head(self):
        """Whether the head waiter is parked (True), is a normal head waiter (False), or the queue is empty (None)."""
        with self.engine.slot_cv:
            w = self.engine.admission.waiters
            return w[0].parked if w else None

    def reply(self, req, timeout=30.0):
        """The request's reply once its thread ends; fails if it errored or is still running."""
        req["thread"].join(timeout)
        self.assertFalse(req["thread"].is_alive(), f"{req['thread'].name} still running after {timeout} s")
        self.assertEqual([str(e) for e in req["errors"]], [], "the request failed")
        return [t for t in req["got"] if t != 257]

    def test_a_card1_refusal_repicks_a_card0_slot(self):
        """Card 1 refuses: the request re-picks the free card-0 slot and is answered (no 500)."""
        self.start_pool()
        req = self.gen(CARD0_BUSY, 64, "s1")
        self.assertEqual(self.reply(req), list(b"ok, done."))
        self.assertEqual(self.bgen_slots(), [1, 0], "it did not refuse on card 1 then run on card 0")
        with self.engine.slot_cv:
            self.assertFalse(any(self.engine.slot_busy), self.engine.slot_busy)

    def test_an_admission_copy_refusal_repicks_a_card0_slot(self):
        """FX5f: a replica card that cannot fit the admission COPY (no free VRAM) answers with `ERR
        context_no_room_card` IN PLACE OF the BADM line (after the read's DONE) - so the BGEN loop re-picks a card
        that has room, instead of ending the request on the empty reply its token-less read left. `--badm2` makes the
        read make no token (a first-in-batch pool copy), exactly the path the refusal is on; the slot was never
        written, so it is handed back untouched."""
        self.start_pool(badm2=True)
        req = self.gen(ADMIT_REFUSED, 64, "s5")
        self.assertEqual(self.reply(req), list(b"ok, done."),
                         "the admission-copy refusal ended the request short instead of re-picking")
        self.assertEqual(self.bgen_slots(), [1, 0], "it did not refuse the card-1 admission then run on the card-0 slot")
        with self.engine.slot_cv:
            self.assertFalse(any(self.engine.slot_busy), self.engine.slot_busy)

    def test_with_card0_busy_it_waits_then_runs(self):
        """Card 1 refuses and card 0 is busy: the request waits for a slot (no busy-loop) and runs once card 0 frees."""
        self.start_pool()
        self.occupy(0)                                  # card 0 (slot 0) busy throughout the wait
        req = self.gen(CARD0_BUSY, 64, "s2")
        # it refuses on card 1, card 0 is busy, so it parks in the admission queue for card 0: it KEEPS its place
        # (still counted as waiting) but `may_go` skips it, so it does not block a later request off a free card.
        self.until(lambda: self.bgen_slots() == [1] and self.waiting_for_a_slot() == 1,
                   "the refused request parked in the queue for a free card-0 slot")
        self.assertTrue(req["thread"].is_alive(), "the request ended instead of waiting")
        self.assertFalse(self.engine.ctl.locked(), "a request waiting for a slot must not hold the control lines")
        self.assertEqual(self.bgen_slots(), [1], "it had not refused on card 1 and gone to the wait yet")
        self.free(0)                                    # card 0 frees: the waiting request takes it
        self.assertEqual(self.reply(req), list(b"ok, done."))
        self.assertEqual(self.bgen_slots(), [1, 0], "after the wait it did not run on the freed card-0 slot")

    def test_every_card_refusing_ends_in_a_503_not_a_500(self):
        """Every card refuses it in turn: after NO_ROOM_ROUNDS passes it gives up with NoRoomAnyCard (a 503), never 500."""
        self.start_pool()
        req = self.gen(BOTH_FULL, 64, "s3")
        req["thread"].join(40)
        self.assertFalse(req["thread"].is_alive(), "the request is still looping after the rounds ran out")
        self.assertEqual(len(req["errors"]), 1, req["errors"])
        self.assertIsInstance(req["errors"][0], NoRoomAnyCard, req["errors"][0])
        # every round tried both cards, and the last round gave up: 2 * NO_ROOM_ROUNDS - 1 attempts, not more
        self.assertLessEqual(len(self.bgen_slots()), 2 * type(self.engine).NO_ROOM_ROUNDS, self.bgen_slots())
        self.assertGreaterEqual(len(self.bgen_slots()), 2 * type(self.engine).NO_ROOM_ROUNDS - 1, self.bgen_slots())

    def test_a_refusal_waiting_for_one_card_does_not_block_a_free_one(self):
        """A request refused on card 1 that can only wait for the busy card 0 PARKS in the admission queue: it keeps
        its place (not starving at the tail) but a later request still takes the free card-1 slot, because `may_go`
        skips parked waiters when it finds the head (no head-of-line blocking)."""
        self.start_pool()
        self.occupy(0)                                  # card 0 (slot 0) busy: "first" can only wait for it
        first = self.gen(CARD0_BUSY, 64, "first")       # refused on card 1, so excluded to the busy card 0
        self.until(lambda: self.bgen_slots() == [1] and self.waiting_for_a_slot() == 1,
                   "the refused request parked in the queue for card 0")          # parked, but still holding its place
        self.assertTrue(first["thread"].is_alive(), "the waiting request ended instead of waiting")
        later = self.gen(PLAIN, 64, "later")            # takes the free card-1 slot (slot 1) while "first" is parked
        self.assertEqual(self.reply(later, 20), list(b"ok, done."),
                         "the later request was blocked behind the parked one instead of taking the free card")
        self.assertEqual(self.bgen_slots(), [1, 1], "the later request did not run on the free card-1 slot")
        self.assertEqual(self.waiting_for_a_slot(), 1, "the parked request lost its place in the queue")
        self.assertTrue(first["thread"].is_alive(), "the excluded request finished before card 0 was freed")
        self.free(0)                                    # card 0 frees: the parked request unparks (same place) and runs
        self.assertEqual(self.reply(first), list(b"ok, done."), "the excluded request was starved after card 0 freed")

    def test_a_refused_request_stays_unparked_when_every_slot_is_busy(self):
        """FX5g: a refused request parks ONLY for its exclusion - when EVERY slot is busy (nothing free even ignoring
        the exclusion) it stays an ordinary waiter at the head, unparked, instead of giving up its place for nothing."""
        self.start_pool()
        self.occupy(0)                                  # card 0 (slot 0) busy: the refused request cannot re-pick there
        first = self.gen(CARD0_BUSY, 64, "first")       # refused on card 1, excluded to the busy card 0
        # it parks while card 1 is free (a slot free ONLY on the excluded card)...
        self.until(lambda: self.bgen_slots() == [1] and self.parked_head() is True, "it parked for the excluded card 1")
        self.occupy(1)                                  # now EVERY slot is busy: nothing is free even without the exclusion
        self.until(lambda: self.parked_head() is False, "it unparked to a normal waiter once nothing was free")
        self.assertEqual(self.waiting_for_a_slot(), 1, "it left the queue instead of keeping its head place")
        self.assertTrue(first["thread"].is_alive(), "the request ended instead of waiting")
        self.free(0)                                    # card 0 (an allowed card) frees: the head waiter runs on it
        self.assertEqual(self.reply(first), list(b"ok, done."), "the un-parked head waiter did not run once card 0 freed")


ROOT = Path(__file__).resolve().parents[2]
CTX = 4096
GIVEUP = "no GPU card has free VRAM for a 5000-token prompt (refused on every card 3 times)"
BODIES = [("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
          ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
          ("/v1/responses", {"input": "hi", "max_output_tokens": 20})]


class NoRoomEngine(MockEngine):
    """A batch-less engine whose turn dies the way the BGEN loop gives up: `NoRoomAnyCard` (an EngineError/ValueError).
    It yields a heartbeat first so a stream has started (headers out) before the refusal, like a mid-stream failure."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield None
        raise NoRoomAnyCard(GIVEUP)


class NoRoomStatus(unittest.TestCase):
    """`NoRoomAnyCard` reaches a handler as a transient 503 (never the EngineError 500 / a 400), and mid-stream as the
    path's own error event written into the open 200 stream - not a bare status line appended to it."""

    def base(self):
        tok = ByteTokenizer()
        svc = Service(NoRoomEngine(tok, "ok", max_context=CTX), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    def test_a_give_up_is_a_503_not_a_500_or_400(self):
        base = self.base()
        for path, body in BODIES:
            req = urllib.request.Request(base + path, data=json.dumps({"model": "basalt", **body}).encode(),
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as cm:      # the answer is an error status
                urllib.request.urlopen(req, timeout=30)
            text = cm.exception.read().decode()
            self.assertEqual(cm.exception.code, 503, (path, text))
            self.assertIn("no GPU card has free VRAM", text, (path, text))

    def test_mid_stream_is_an_error_event_not_a_status_line(self):
        base = self.base()
        for path, body in BODIES:
            req = urllib.request.Request(base + path, data=json.dumps({"model": "basalt", **body, "stream": True}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:         # 200: the stream's headers were already out
                self.assertEqual(r.status, 200, path)
                raw = r.read().decode()
            self.assertIn("no GPU card has free VRAM", raw, (path, raw))
            self.assertIn("data:", raw, (path, raw))                   # an error event in the stream body
            self.assertNotIn("HTTP/1.1 503", raw, (path, raw))         # no status line written into the open stream
            self.assertNotIn("503 Service", raw, (path, raw))


def stub_engine(n=4, cards=(0, 0, 1, 1)):
    """A ProcessEngine with just the per-slot state `_give_slot_back` reads, no process started."""
    e = ProcessEngine.__new__(ProcessEngine)
    e.batch = n
    e.slot_order = list(range(n))
    e.slot_busy = [False] * n
    e.slot_held = [0] * n
    e.slot_used = [0.0] * n
    e.slot_owner = {}
    e.slot_thread = [None] * n
    e.slot_card = list(cards)
    e.slot_epoch = [0] * n
    e.slot_cv = threading.Condition()
    e.card_load = SimpleNamespace(cursor=0)
    return e


class GiveSlotBack(unittest.TestCase):
    """The give-back contract (called by `_give_slot_back`): on a FIRST-run refusal it restores the owner/thread/held
    the run displaced and only moves `slot_epoch` forward (never an older value); after a give-way the captured state is
    dropped (`prev` is None) so it only frees the slot and bumps the epoch; the round-robin cursor is restored only if
    nothing else moved it, and a captured None cursor is a real value to restore."""

    @staticmethod
    def prev(slot=0, **kw):
        base = {"slot": slot, "thread": None, "owner": False, "owner_val": None, "held": 0,
                "cursor_captured": False, "cursor_before": None, "cursor_after": None}
        base.update(kw)
        return base

    def test_first_run_refusal_restores_the_slot_and_bumps_the_epoch_forward(self):
        e = stub_engine()
        e.slot_epoch[0] = 5
        e.card_load.cursor = 1
        prev = self.prev(0, thread=777, owner=True, owner_val="sessA", held=1234,
                         cursor_captured=True, cursor_before=1, cursor_after=0)
        with e.slot_cv:
            e.slot_thread[0] = 4242          # claim moved it
            e.slot_owner[0] = "refuser"      # claim took ownership
            e.slot_held[0] = 0               # _hold(slot, 0)
            e.slot_epoch[0] = 6              # _hold advanced the epoch (5 -> 6)
            e.card_load.cursor = 0           # the fresh claim advanced the cursor to cursor_after
            e.slot_busy[0] = True
            e._give_slot_back(0, prev)
        self.assertEqual(e.slot_thread[0], 777)
        self.assertEqual(e.slot_owner[0], "sessA")
        self.assertEqual(e.slot_held[0], 1234)
        self.assertEqual(e.slot_epoch[0], 7)                 # 6 + 1: forward, never rolled back to the captured 5
        self.assertEqual(e.card_load.cursor, 1)              # cursor == cursor_after (0): restored to before (1)
        self.assertFalse(e.slot_busy[0])

    def test_a_give_way_refusal_frees_without_restoring_the_old_owner(self):
        # after a give-way run_prev was dropped to None: the slot holds THIS request's partial read under its own
        # ownership, so the give-back must not resurrect some other session's owner/held.
        e = stub_engine()
        e.slot_owner[2] = "me"; e.slot_held[2] = 500; e.slot_thread[2] = 99
        e.slot_epoch[2] = 4; e.card_load.cursor = 3
        with e.slot_cv:
            e.slot_busy[2] = True
            e._give_slot_back(2, None)
        self.assertEqual(e.slot_owner[2], "me")              # left alone (the old conversation is not restored)
        self.assertEqual(e.slot_held[2], 500)                # the partial read stays; only freed + epoch bumped
        self.assertEqual(e.slot_thread[2], 99)
        self.assertEqual(e.slot_epoch[2], 5)                 # bumped forward (marks this request's content as changed)
        self.assertEqual(e.card_load.cursor, 3)              # untouched (nothing was captured)
        self.assertFalse(e.slot_busy[2])

    def test_the_epoch_only_ever_moves_forward(self):
        e = stub_engine()
        e.slot_epoch[0] = 9                                  # higher than any value a stale capture could hold
        with e.slot_cv:
            e.slot_busy[0] = True
            e._give_slot_back(0, self.prev(0))               # prev captured no epoch at all
        self.assertEqual(e.slot_epoch[0], 10)                # 9 + 1, never an assignment to an older value

    def test_the_cursor_is_restored_only_if_nobody_moved_it(self):
        e = stub_engine()
        prev = self.prev(0, cursor_captured=True, cursor_before=1, cursor_after=0)
        with e.slot_cv:
            e.card_load.cursor = 2                           # another claim advanced it past cursor_after
            e.slot_busy[0] = True
            e._give_slot_back(0, prev)
        self.assertEqual(e.card_load.cursor, 2)              # left as the other request set it

    def test_a_captured_none_cursor_is_still_restored(self):
        e = stub_engine()
        e.card_load.cursor = 7                               # claim advanced it from a captured None (CardLoad.cursor 7 now)
        prev = self.prev(0, cursor_captured=True, cursor_before=None, cursor_after=7)
        with e.slot_cv:
            e.slot_busy[0] = True
            e._give_slot_back(0, prev)                       # cursor still == cursor_after (7): untouched
        self.assertIsNone(e.card_load.cursor)                # restored to the captured None, not skipped as "missing"

    def test_an_ownerless_slot_is_left_ownerless(self):
        e = stub_engine()
        with e.slot_cv:
            e.slot_owner[1] = "refuser"
            e.slot_busy[1] = True
            e._give_slot_back(1, self.prev(1))
        self.assertNotIn(1, e.slot_owner)
        self.assertFalse(e.slot_busy[1])


if __name__ == "__main__":
    unittest.main()
