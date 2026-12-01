"""What length a request waiting for the control lines is worth to a request that is reading its prompt.

A long prompt read gives way (BYIELD, serve/engine/process.py `ask_yield`) to a waiting prompt under half its
length, and a waiting request used to name its whole prompt there. A second request that continues a reply cut
short has almost none of that left to read - the slot it is going to runs on the conversation its session left
there - so it is the shortest wait in the pool and must be the one that is given way to. `_generate_batched`'s
`to_read` is what it names instead: the prompt less what a slot already holds for it.

The requests go straight into `ProcessEngine.generate_batched` behind the fake engine of test_parallel, because
the case is the engine's own: a slot idle with one session's conversation, a long read holding the control lines,
and that session's next request waiting. One slot is held busy the way a decoding request holds one, so no
request is alone and every one of them takes the batch path (BGEN) the waiting lengths feed. `--nopp` keeps the
fake quiet while it reads (as a pool engine reading beside the windows is), which is what runs `ask_yield`;
`--reuse` is the fake's conversation cache, so a prompt that continues one reads only its rest. FAKE_READ_STEP
below slows the fake's prompt read, so the wait lasts long enough to be observed."""
import os
import threading
import time
import unittest
from unittest import mock

from serve.tests import test_parallel

FAKE_SLOW = test_parallel.FAKE_BATCH.replace(
    "STEP = 0.02\n",
    'STEP = 0.02\nRSTEP = float(os.environ.get("FAKE_READ_STEP") or 0) or STEP / 2\n',   # a test can slow the read
).replace("time.sleep(STEP / 2)", "time.sleep(RSTEP)")

A_IDS = list(b"alpha " * 250)               # the request that reads: 1500 tokens
B1_IDS = list(b"beta " * 400)               # the continuation's first pass: 2000 tokens
F_IDS = list(b"gamma" * 400) + [1, 2, 3]    # 2003 tokens, as long as that continuation's second prompt is
G_IDS = list(b"gamma" * 480) + [1, 2, 3]    # 2403 tokens: a prompt longer than what that session's slot holds
BUSY = 3                                    # the slot somebody else is decoding in throughout
READ_STEP = "0.05"                          # the fake's sleep per 32-token chunk of a prompt read: 1500 take ~2.3 s


class PoolWaiterYield(unittest.TestCase):
    # the fake-engine helpers of test_parallel (its methods, not its class: its class would run its own tests again)
    start = test_parallel.ParallelService.start
    tearDown = test_parallel.ParallelService.tearDown

    def setUp(self):
        super().setUp()
        for patcher in (mock.patch.object(test_parallel, "FAKE_BATCH", FAKE_SLOW),
                        mock.patch.dict(os.environ, {"FAKE_READ_STEP": READ_STEP})):
            patcher.start()
            self.addCleanup(patcher.stop)

    # what the engine saw

    def fake_log(self):
        """What the fake engine logged: the runs it got, and the reads it gave way on."""
        return self.log.read_text().splitlines() if self.log and self.log.exists() else []

    def until(self, value, what, timeout=40.0):
        """`value()` until it is truthy (max `timeout` s); fails showing the fake's log and what it was sent."""
        end = time.time() + timeout
        while time.time() < end:
            got = value()
            if got:
                return got
            time.sleep(0.02)
        self.fail(f"no {what} in {timeout} s; log={self.fake_log()}")

    # the engine's two records, tagged with the request that made each entry

    def watch_sends(self):
        """Every line the server sent to the engine, in order, as (seq, request, line)."""
        sent, real, lock = [], self.engine._send, threading.Lock()

        def send(line):
            with lock:
                sent.append((len(sent), threading.current_thread().name, line))
            real(line)

        self.engine._send = send
        self.addCleanup(setattr, self.engine, "_send", real)
        return sent

    def watch_waits(self, on_wait=None):
        """The length each request registered while it waited for the control lines, as (request, tokens).
        `on_wait` (optional) is called there, with that request's name and the length it named."""
        waits, real = [], self.engine._take_control

        def take(cancel, plen, after_epoch=None):
            def body():
                name = threading.current_thread().name
                waits.append((name, plen))
                if on_wait:
                    on_wait(name, plen)
                return (yield from real(cancel, plen, after_epoch))     # the caller's `ok = yield from` needs its value

            return body()

        self.engine._take_control = take
        self.addCleanup(setattr, self.engine, "_take_control", real)
        return waits

    def sent_to(self, sent, request, head):
        """The lines `request` sent starting with `head`, in order."""
        return [s for s in sent if s[1] == request and s[2].startswith(head)]

    def registered(self, waits, request):
        """The lengths `request` registered, in order: one per wait it waited in."""
        return [p for r, p in waits if r == request]

    # one request

    def gen(self, ids, max_new, session, name):
        """`generate_batched` in a thread named `name`: (thread, its tokens, its errors, its cancel)."""
        got, errors, cancel = [], [], threading.Event()

        def body():
            try:
                for t in self.engine.generate_batched(ids, max_new, {}, cancel, session=session):
                    if t is not None:
                        got.append(t)
            except Exception as exc:              # reported by finish(), with the fake's log beside it
                errors.append(exc)

        thread = threading.Thread(target=body, name=name, daemon=True)      # a bounded join, never a hung interpreter
        thread.start()
        return {"thread": thread, "got": got, "errors": errors, "cancel": cancel}

    def finish(self, request, timeout=90.0):
        """Its tokens once its thread ends, failing on an error or a thread that is still running."""
        request["thread"].join(timeout)
        self.assertFalse(request["thread"].is_alive(), f"{request['thread'].name} still running after {timeout} s")
        self.assertEqual([str(e) for e in request["errors"]], [], "the request failed")
        return [t for t in request["got"] if t != 257]      # the reply, without the end-of-turn token

    # the state around them

    def occupy(self, slot):
        """A slot somebody else is decoding in, so no request here is alone and none takes the solo path."""
        with self.engine.slot_cv:
            self.engine.slot_busy[slot] = True
            self.engine.slot_cv.notify_all()

    def held_slot(self, session):
        """The idle slot holding `session`'s conversation, and the tokens of a prompt it covers: (slot, tokens)."""
        e = self.engine
        with e.slot_cv:
            got = [(b, e.slot_held[b]) for b in e.slot_order
                   if not e.slot_busy[b] and e.slot_owner.get(b) == session and e.slot_held[b] > 0]
        self.assertEqual(len(got), 1, f"expected one idle slot of {session}, got {got}")
        return got[0]

    def take_slot(self, slot):
        """Another request moves into `slot`: it is busy and its conversation is no longer the old session's."""
        with self.engine.slot_cv:
            self.engine.slot_busy[slot] = True
            self.engine.claim_slot(slot, "s8")
            self.engine._hold(slot, 0)

    def watch_picks(self, on_pick):
        """`on_pick(request, size)` runs in the requesting thread just before it looks for a slot to run in."""
        real = self.engine.pick_placement

        def pick(meet, size, session=None):
            on_pick(threading.current_thread().name, size)
            return real(meet, size, session)

        self.engine.pick_placement = pick

    def drop_slots(self, slots):
        """Slots the test occupied are free again, holding nothing and with their epoch untouched."""
        e = self.engine
        with e.slot_cv:
            for b in slots:
                e.slot_busy[b] = False
            e.slot_cv.notify_all()

    def free_slot(self, slot, held):
        """The pass that held `slot` ends: idle again with its conversation, and its epoch moved, which is what a
        request waiting for a slot reads as "run PMATCH again"."""
        with self.engine.slot_cv:
            self.engine._hold(slot, held)
            self.engine.slot_busy[slot] = False
            self.engine.slot_cv.notify_all()

    def waiting_for_a_slot(self):
        """The requests in the admission queue: waiting for a free slot, holding neither the lines nor a slot."""
        with self.engine.slot_cv:
            return len(self.engine.admission.waiters)

    def continue_from(self, session):
        """That session's first pass, cut short by its length: (its tokens, its second prompt, the idle slot it
        goes on in, the tokens of that prompt the slot already holds)."""
        first = self.finish(self.gen(B1_IDS, 3, session, "first"))
        self.assertEqual(first, list(b"ok,"), "the first pass did not stop at its length")
        slot, held = self.held_slot(session)
        second = B1_IDS + first
        self.assertLess(held, len(second), f"the slot holds all of the second prompt ({held} of {len(second)})")
        return first, second, slot, held

    # the cases

    def test_a_continuation_held_in_a_slot_is_given_way_to(self):
        """The prompt a slot holds the start of waits with only its rest, and a reading request gives way to it."""
        self.start(BUSY + 2, nopp=True, reuse=True)
        self.occupy(BUSY)
        sent, waits = self.watch_sends(), self.watch_waits()
        _, second, slot, held = self.continue_from("s1")

        reader = self.gen(A_IDS, 16, "s2", "reader")
        self.until(lambda: self.sent_to(sent, "reader", "BGEN"), "the reader's run")
        rest = self.gen(second, 16, "s1", "rest")

        yield_sent = self.until(lambda: self.sent_to(sent, "reader", "BYIELD"), "the reader being asked to give way")
        run = self.until(lambda: self.sent_to(sent, "rest", "BGEN"), "the continuation's run")
        self.assertLess(yield_sent[0][0], run[0][0], f"{yield_sent} after {run}: it did not go first")
        resumed = self.until(lambda: self.sent_to(sent, "reader", "BGEN")[1:], "the reader resuming")
        self.assertLess(run[0][0], resumed[0][0], f"the reader ran again before {run} had")
        # the read that gave way was the reader's, and the continuation went on in the slot holding its conversation
        self.assertEqual([l.split()[1] for l in self.fake_log() if l.startswith("YIELD ")],
                         [self.sent_to(sent, "reader", "BGEN")[0][2].split()[1]])
        self.assertEqual(run[0][2].split()[1], str(slot), "it did not run in the slot that held its conversation")

        # what it parked in its slot is the prefix its own next wait counts
        parked = int([l for l in self.fake_log() if l.startswith("YIELD ")][0].split()[2])
        self.assertEqual(self.registered(waits, "reader")[1], len(A_IDS) - parked,
                         "the reader waited again with more than it had left to read")

        self.assertEqual(self.registered(waits, "rest")[0], len(second) - held,
                         "it waited with more than the tokens it had left to read")
        self.assertEqual(self.registered(waits, "reader")[0], len(A_IDS))
        self.assertGreater(2 * len(second), len(A_IDS), "its whole prompt was short enough to be given way to already")
        self.assertLessEqual(2 * (len(second) - held), len(A_IDS), "the rest of it was not one to give way to")

        self.assertEqual(self.finish(rest), list(b" done."))
        self.assertEqual(self.finish(reader), list(b"ok, done."))
        self.assertEqual(self.engine.waiting, 0)
        self.assertFalse(self.engine.ctl.locked())

    def test_a_fresh_prompt_just_as_long_is_not(self):
        """A prompt of the same length that no slot holds still waits with all of it: the reader keeps the lines."""
        self.start(BUSY + 2, nopp=True, reuse=True)
        self.occupy(BUSY)
        sent, waits = self.watch_sends(), self.watch_waits()
        _, second, _, _ = self.continue_from("s1")
        self.assertEqual(len(F_IDS), len(second), "the fresh prompt is meant to be as long as the held one")

        reader = self.gen(A_IDS, 16, "s2", "reader")
        self.until(lambda: self.sent_to(sent, "reader", "BGEN"), "the reader's run")
        fresh = self.gen(F_IDS, 16, "s9", "fresh")
        self.until(lambda: self.registered(waits, "fresh"), "the fresh prompt waiting")

        self.assertEqual(self.registered(waits, "fresh")[0], len(F_IDS), "a fresh prompt waited with less than itself")
        self.assertGreater(2 * len(F_IDS), len(A_IDS), "this length is one a reader is meant to give way to")
        reader_tokens = self.finish(reader)                    # read to its end, never interrupted
        self.assertFalse(self.sent_to(sent, "reader", "BYIELD"), "the reader gave way to a prompt as long as itself")
        self.assertNotIn("YIELD", [l.split()[0] for l in self.fake_log()])
        self.assertLess(self.sent_to(sent, "reader", "BGEN")[0][0], self.sent_to(sent, "fresh", "BGEN")[0][0])

        self.assertEqual(fresh_tokens := self.finish(fresh), list(b"ok, done."))
        self.assertEqual(reader_tokens, list(b"ok, done."))
        self.assertEqual(self.engine.waiting, 0)

    def test_a_slot_another_request_took_holds_nothing(self):
        """Between the two passes another request takes the slot: its conversation is gone, and so is the short wait."""
        self.start(BUSY + 2, nopp=True, reuse=True)
        self.occupy(BUSY)
        sent, waits = self.watch_sends(), self.watch_waits()
        _, second, slot, _ = self.continue_from("s1")
        self.take_slot(slot)

        reader = self.gen(A_IDS, 16, "s2", "reader")
        self.until(lambda: self.sent_to(sent, "reader", "BGEN"), "the reader's run")
        taken = self.gen(second, 16, "s1", "taken")
        self.until(lambda: self.registered(waits, "taken"), "the continuation waiting")

        self.assertEqual(self.registered(waits, "taken")[0], len(second),
                         "it waited with a slot's hold that another request had taken")
        reader_tokens = self.finish(reader)
        self.assertFalse(self.sent_to(sent, "reader", "BYIELD"), "the reader gave way to a prompt as long as itself")
        self.assertNotIn("YIELD", [l.split()[0] for l in self.fake_log()])

        self.assertEqual(self.finish(taken), list(b" done."))
        self.assertEqual(reader_tokens, list(b"ok, done."))
        self.assertEqual(self.engine.waiting, 0)

    def test_a_session_slot_holding_nothing_of_it_stops_being_counted(self):
        """PMATCH answered 0: the session's slot holds another agent's history, and no later wait may name it."""
        self.start(BUSY + 2, nopp=True, reuse=True)
        self.occupy(BUSY)
        taken, its = [], []             # the slots held busy for it, and the lengths it waited with

        def on_wait(request, plen):
            if request == "new":
                its.append(plen)

        def on_pick(request, size):
            if request != "new" or size != len(G_IDS) or taken:
                return
            e = self.engine
            with e.slot_cv:             # that agent's own pass is in the only slot of its session: nothing free to run in
                taken.extend(b for b in e.slot_order if not e.slot_busy[b])
                for b in taken:
                    e.slot_busy[b] = True

        sent, waits = self.watch_sends(), self.watch_waits(on_wait)
        self.watch_picks(on_pick)
        _, _, mine, held = self.continue_from("s1")     # s1 owns `mine`, holding a conversation of its own
        self.assertLess(held, len(G_IDS), "its session's slot is meant to hold less than the new prompt")
        self.assertLessEqual(2 * (len(G_IDS) - held), len(A_IDS), "the rest the fallback names is one to give way to")
        self.assertGreater(2 * len(G_IDS), len(A_IDS), "its whole prompt is not one to give way to")

        reader = self.gen(A_IDS, 16, "s2", "reader")
        self.until(lambda: self.sent_to(sent, "reader", "BGEN"), "the reader's run")
        new = self.gen(G_IDS, 16, "s1", "new")

        self.until(lambda: its, "the new request waiting")
        self.assertEqual(its[0], len(G_IDS) - held,
                         "its first wait did not name the rest its session's slot seemed to hold")
        # the reader gives way to that rest, and the new request then waits for a slot: PMATCH has run, and the pool
        # has nothing free for it
        self.until(lambda: self.sent_to(sent, "reader", "BYIELD"), "the reader giving way once")
        self.until(lambda: taken, "the new request's turn to pick a slot")
        self.until(lambda: self.waiting_for_a_slot() == 1, "the new request waiting for a slot")
        self.until(lambda: len(self.sent_to(sent, "reader", "BGEN")) > 1, "the reader resuming its read")
        # the pass that ran in its session's slot ends there: idle again, and PMATCH will read it as holding nothing
        self.drop_slots([b for b in taken if b != mine])
        self.free_slot(mine, held)
        self.until(lambda: len(its) > 1, "the new request waiting for the lines again")
        self.assertEqual(its[1], len(G_IDS),
                         "a later wait named its session's slot again, though PMATCH had said it holds nothing of it")
        # it named the whole prompt while the reader was still reading it: no second read is asked to give way
        self.assertTrue(self.engine.ctl.locked(), "the reader was not still reading when it waited again")
        self.assertEqual(self.engine.waiting, 1, "it was not the one wait the reader could have given way to")
        reader_tokens = self.finish(reader)
        self.assertEqual(len(self.sent_to(sent, "reader", "BYIELD")), 1, "the reader gave way to the same request twice")
        self.assertEqual(len([l for l in self.fake_log() if l.startswith("YIELD ")]), 1)

        self.assertEqual(self.finish(new), list(b"ok, done."))
        self.assertEqual(reader_tokens, list(b"ok, done."))
        self.assertEqual(self.engine.waiting, 0)
        self.assertFalse(self.engine.ctl.locked())


if __name__ == "__main__":
    unittest.main()
