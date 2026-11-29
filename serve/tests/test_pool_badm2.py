"""gpu-mode pool mode: a BGEN answered `BADM <slot> 2` - "continues", and the admission streamed no token.

The server parses BADM 2 (serve/engine/process.py ~1090-1095) and the one-GPU in-slot path already answers it; these
cover it where every request is a BGEN. The fake engine of test_parallel runs behind the real ProcessEngine and
Service; its --badm2 flag answers a pool admission with `DONE 0` and `BADM <slot> 2` and then makes every token in
the slot's own windows (BT lines), never a T line. --hold-first/--hold-second hold one round of a slot until the
test writes the file, --rx records every line the engine was sent. (As in the BADM 1 tests, the fake sends no PT or
RESUME line before the BADM, as a real pool engine may.)"""
import json
import threading
import time
import unittest
import urllib.request

import pytest

from serve.tests import test_parallel

REPLY = "ok, done."                   # what the fake answers, one token per byte (ByteTokenizer)
LONG = "ok, " + "la " * 15 + "done."  # its reply to a prompt holding LONGREPLY: 55 tokens


def until(cond, timeout=20.0, step=0.02):
    """Whether `cond()` held within `timeout` s."""
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(step)
    return bool(cond())


class PoolBadm2(unittest.TestCase):
    # the fake-engine helpers of test_parallel (its methods, not its class: its class would run its own tests again)
    start = test_parallel.ParallelService.start
    tearDown = test_parallel.ParallelService.tearDown
    chat = test_parallel.ParallelService.chat
    get = test_parallel.ParallelService.get

    def lines(self):
        """What the fake engine logged: the request lines it got and the BT/BADM lines it sent."""
        return self.log.read_text().splitlines()

    def received(self):
        """Every line the fake engine was sent (--rx): what the server wrote to the engine."""
        return self.rx.read_text().splitlines() if self.rx and self.rx.exists() else []

    def wait(self, value, what, timeout=20.0):
        """`value()` until it is truthy (max `timeout` s); fails showing the fake's log and what it received."""
        end = time.time() + timeout
        while time.time() < end:
            got = value()
            if got:
                return got
            time.sleep(0.02)
        self.fail(f"no {what} in {timeout} s; log={self.lines()} rx={self.received()}")

    def admitted(self, timeout=20.0):
        """The slot the fake admitted a request into, from the `BADM <slot> 2` line it logged. That line is the
        fake's own printout, so it checks that the run really took the BADM 2 path; the tests assert on what the
        server did with it."""
        f = self.wait(lambda: next((l.split() for l in self.lines() if l.startswith("BADM ")), None),
                      "a BADM line", timeout)
        self.assertEqual(f[2], "2", f)
        return int(f[1])

    def require(self, ok, what):
        """A precondition of an expected-failure test: a RuntimeError, an error the xfail cannot count as its
        expected failure, so only the held-count assert can be the test's expected AssertionError failure."""
        if not ok:
            raise RuntimeError(f"{what}; log={self.lines()} rx={self.received()}")

    def admitted_checked(self, timeout=20.0):
        """admitted() for the expected-failure tests: a missing admission raises RuntimeError, not self.fail."""
        if not until(lambda: any(l.startswith("BADM ") for l in self.lines()), timeout):
            raise RuntimeError(f"no BADM line in {timeout} s; log={self.lines()} rx={self.received()}")
        f = next(l.split() for l in self.lines() if l.startswith("BADM "))
        if f[2] != "2":
            raise RuntimeError(f"the admission was not BADM 2: {f}")
        return int(f[1])

    def first_token(self, gen, timeout=20.0):
        """The generator's first token, taken in a thread so a server that never yields one fails this test instead of
        hanging it: a bare `next(gen)` has no deadline. The queue's `None` beats are not tokens. The thread ends with
        the generator suspended in it, so the test still closes the generator from this thread."""
        got = []

        def take():
            for t in gen:
                if t is not None:
                    got.append(t)
                    return
            got.append("end")

        th = threading.Thread(target=take)
        th.daemon = True
        th.start()
        th.join(timeout)
        self.assertFalse(th.is_alive(), f"no token in {timeout} s; log={self.lines()} rx={self.received()}")
        self.assertNotEqual(got[0], "end", f"its generator ended with no token; log={self.lines()} rx={self.received()}")
        return got[0]

    def streamed(self, text, into, max_tokens=64):
        """A streamed chat request: every content delta arrives in `into`; -> the usage line, or None."""
        body = {"model": "basalt", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                j = json.loads(line[5:])
                d = (j.get("choices") or [{}])[0].get("delta", {}).get("content")
                if d:
                    into.append(d)
                if j.get("usage"):
                    return j["usage"]
        return None

    def stop_engine(self):
        """Shut this engine and its server down (tearDown can only reach the last one started)."""
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        if getattr(self, "engine", None):
            self.engine.unload()
            self.engine = None
        if getattr(self, "tmp", None):
            self.tmp.cleanup()
            self.tmp = None

    def test_the_first_streamed_token_comes_from_the_slots_first_bt_line(self):
        """A pool request answered BADM 2 streams nothing at its admission: held before its first window, the client
        gets nothing; released, its very first character and all the rest arrive from the slot's BT lines."""
        self.start(4, slot_cache=True, slotcards="0,0,1,1", badm2=True, multi=1, hold_first=True, rx=True)
        deltas, usage = [], {}

        def go():
            usage.update(self.streamed("first question", deltas) or {})

        th = threading.Thread(target=go)
        th.daemon = True
        th.start()
        slot = self.admitted()
        self.assertEqual(deltas, [])            # no T line was streamed, and no token is awaited before the reply
        self.assertNotIn(f"BTW {slot}", self.lines())    # the slot had made no BT line either: its first round is held
        self.gate_first.touch()                 # let the slot's first window run
        th.join(30)
        self.assertFalse(th.is_alive(), deltas)
        self.assertIn(f"BTW {slot}", self.lines())       # the first BT line, which the token came on, did go out
        self.assertEqual(deltas[0], "o")        # its first token: from `BT <slot> ...`, not from a T line
        self.assertEqual("".join(deltas), REPLY)
        self.assertEqual(usage["completion_tokens"], len(REPLY) + 1)     # + the stop token, which is never streamed
        self.assertNotIn("GEN", {l.split()[0] for l in self.lines()})    # it stayed a BGEN in its slot

    def test_max_tokens_n_over_badm_2_is_n_streamed_tokens(self):
        """Cut at max_tokens N: the slot's windows feed exactly N tokens, the stream holds their N characters and
        ends "length"."""
        self.start(4, slot_cache=True, slotcards="0,0,1,1", badm2=True, rx=True)
        r = self.chat("a long one LONGREPLY", max_tokens=40)
        c = r["choices"][0]
        self.assertEqual(c["finish_reason"], "length")
        self.assertEqual(c["message"]["content"], LONG[:40])
        self.assertEqual(r["usage"]["completion_tokens"], 40)
        self.admitted()
        self.assertTrue(until(lambda: not any(self.engine.slot_busy)), self.engine.slot_busy)

    def held_after_bdone(self, badm2):
        """One lone request in a pool slot over one admission path: -> (slot, its usage, what the slot holds after
        its BDONE). The engine is stopped after it: each path needs its own fake engine."""
        self.start(4, slot_cache=True, slotcards="0,0,1,1", badm2=badm2, rx=True)
        u = self.chat("one question")["usage"]
        # which slot: BADM names it in badm2 mode; on the BADM 1 path the BGEN line does (BADM 1 logs no extra line)
        slot = (self.admitted() if badm2 else
                int(self.wait(lambda: next((l.split()[1] for l in self.lines() if l.startswith("BGEN ")), None),
                              "a BGEN line")))
        ok = until(lambda: not self.engine.slot_busy[slot] and self.engine.slot_held[slot] > 0)
        held, busy = self.engine.slot_held[slot], list(self.engine.slot_busy)
        self.assertTrue(ok, (badm2, slot, busy, held, self.lines()))
        self.stop_engine()
        return slot, u, held

    def test_the_slot_holds_prompt_plus_reply_after_bdone_on_both_admission_paths(self):
        """After BDONE the slot holds its prompt and every token it fed bar the last one - and BADM 2 holds exactly
        what BADM 1 does: BADM 1 subtracts the admission's T token (gen0 = 1), BADM 2 streamed none (gen0 = 0)."""
        both = {b: self.held_after_bdone(b) for b in (False, True)}
        for badm2, (slot, u, held) in both.items():
            self.assertEqual(held, u["prompt_tokens"] + u["completion_tokens"] - 1, (badm2, slot, u, held))
            self.assertEqual(held, u["prompt_tokens"] + len(REPLY), (badm2, slot, u, held))   # its 9 text tokens
        self.assertEqual(both[False][2], both[True][2], both)

    def test_a_cancel_between_badm_2_and_the_first_bt_line_stops_the_slot(self):
        """Cancelled after its slot was admitted and before its first BT line: the engine is told BSTOP <slot>, the
        generator ends without a token, the slot is free and the next request runs in it."""
        self.start(4, slot_cache=True, slotcards="0,0,1,1", badm2=True, multi=1, hold_first=True, rx=True)
        got, cancel, finished = [], threading.Event(), threading.Event()

        def go():
            for t in self.engine.generate(list(b"cancel me"), 64, {}, cancel):
                if t is not None:               # None is the queue's beat, not a token
                    got.append(t)
            finished.set()

        th = threading.Thread(target=go)
        th.daemon = True
        th.start()
        slot = self.admitted()
        self.assertEqual(got, [])               # its first BT line is still held: nothing was streamed
        self.assertTrue(self.engine.slot_busy[slot], self.engine.slot_busy)     # the slot sits there, admitted
        self.assertNotIn(f"BTW {slot}", self.lines())      # ... and its slot had made no BT line when the cancel came
        cancel.set()                            # serve/handler.py:868, the client left
        # the server sits in the slot's queue on a 10 s poll (process.py:1610), so the BSTOP goes out on that poll
        self.assertTrue(until(lambda: f"BSTOP {slot}" in self.received(), 20.0), self.received())
        self.assertTrue(until(finished.is_set, 20.0), self.received())
        self.assertEqual(got, [])
        self.assertTrue(until(lambda: not self.engine.slot_busy[slot], 20.0), self.engine.slot_busy)
        self.assertEqual(self.chat("the next one")["choices"][0]["message"]["content"], REPLY)

    # On BADM 1 the same cancel holds size(), the prompt's whole count: its admission fed the T token already. A twin
    # pinning that cannot run on this fake: it ends a BSTOPped BADM 1 slot with one fed token extra the server counts
    # (measured size() + 1: .k2-logs/k10a3-badm1-held.txt), so only the BADM 2 pair below pins what it claims.
    @pytest.mark.xfail(strict=True, raises=AssertionError)    # the expected failure is ONLY the held-count assert:
    # every precondition of these two tests raises RuntimeError (require/admitted_checked), which this mark does not
    # accept, so a broken setup fails the test instead of xfailing it; strict=True turns a server fix into "unexpected
    # success". Today the BDONE path holds 0: process.py ~1645 guards the hold with `if len(out) > gen0 else 0`. The
    # slot really keeps the prompt's n-1 cells (its last prompt token is not fed), so the right value is size() - 1.
    def test_a_cancel_before_the_first_bt_line_holds_the_prompt_less_one(self):
        """Cancelled between `BADM 2` and the first BT line, its consumer riding the run to its BDONE: the slot holds
        the prompt's token count minus one (its last prompt token is not fed yet)."""
        prompt = list(b"cancel me before the first token")        # 32 tokens: what the engine says `size()` is
        self.start(4, slot_cache=True, slotcards="0,0,1,1", badm2=True, multi=1, hold_first=True, rx=True)
        got, cancel, finished = [], threading.Event(), threading.Event()

        def go():
            for t in self.engine.generate(prompt, 64, {}, cancel):
                if t is not None:               # None is the queue's beat, not a token
                    got.append(t)
            finished.set()

        th = threading.Thread(target=go)
        th.daemon = True
        th.start()
        slot = self.admitted_checked()
        self.require(f"BTW {slot}" not in self.lines(), "the slot made its first BT line before the cancel")
        cancel.set()                            # serve/handler.py:868, the client left
        # the consumer sits in the slot's queue on the 10 s poll (process.py:1610): BSTOP and the ending ride on it
        self.require(until(lambda: f"BSTOP {slot}" in self.received(), 20.0), f"no BSTOP {slot} on the 10 s poll")
        self.require(until(finished.is_set, 20.0), "the generator never ended")
        self.require(got == [], f"a token was streamed after the cancel: {got}")
        # the fake stopped the slot the engine's way: BDONE "cancel" in its log, with no BT line before it
        self.require(any(l == f"BDONE {slot} cancel" for l in self.lines()), f"no BDONE {slot} cancel from the fake")
        self.require(until(lambda: not self.engine.slot_busy[slot], 20.0), f"the slot {slot} stayed busy")
        self.assertEqual(self.engine.slot_held[slot], len(prompt) - 1,
                         f"observed held={self.engine.slot_held[slot]}, expected {len(prompt) - 1}")

    @pytest.mark.xfail(strict=True, raises=AssertionError)    # same guarantee as the test above, and today it holds
    # 0 too, but for the other reason: its consumer never sees the BDONE - closing the generator leaves through the
    # finally path (process.py ~1694), which passes free() (~1164) a stream=None in this no-token case. Fixing only
    # that path flips this test; the ~1645 guard still holds the test above at 0 (shown on copies: .answersK10a4 notes).
    def test_a_cancel_before_the_first_bt_line_on_generator_close_holds_the_prompt_less_one(self):
        """The finally-path twin: the same BADM 2 cancel before any token, but arriving as a disconnect does
        (serve/handler.py ~868-869: cancel set, then the generator closed): after the slot's BDONE it holds
        size() - 1, exactly as the test above."""
        prompt = list(b"cancel me before the first token")
        self.start(4, slot_cache=True, slotcards="0,0,1,1", badm2=True, multi=1, hold_first=True, rx=True)
        cancel = threading.Event()
        gen = self.engine.generate(prompt, 64, {}, cancel)
        beat = []

        def take():                             # the run's first queue item, taken in a thread: a bare next() has
            for t in gen:                       # no deadline on a stuck server. Parked there, the generator stays
                beat.append(t)                  # suspended, so this thread can still close it below.
                return

        th = threading.Thread(target=take)
        th.daemon = True
        th.start()
        th.join(20.0)
        self.require(not th.is_alive() and beat == [None], "the generator's first item was not the queue's beat")
        slot = self.admitted_checked()          # the prompt went out with the run; its BADM names the slot
        self.require(f"BTW {slot}" not in self.lines(), "the slot made its first BT line before the close")
        cancel.set()                            # serve/handler.py:868, the client left
        gen.close()                             # ... and chunks.close() one line later (:869): the finally path out
        # the close sends BSTOP on the spot (as the close-path test below pins), no 10 s poll waits
        self.require(until(lambda: f"BSTOP {slot}" in self.received(), 5.0), f"no BSTOP {slot} on the close")
        self.require(until(lambda: any(l == f"BDONE {slot} cancel" for l in self.lines()), 20.0),
                     f"no BDONE {slot} cancel from the fake")               # the fake may not have written it yet
        self.require(until(lambda: not self.engine.slot_busy[slot], 20.0), f"the slot {slot} stayed busy")
        self.assertEqual(self.engine.slot_held[slot], len(prompt) - 1,
                         f"observed held={self.engine.slot_held[slot]}, expected {len(prompt) - 1}")

    def test_a_cancel_in_the_middle_of_a_multi_token_bt_line_stops_the_slot_at_once(self):
        """multi=2: one BT line carries two tokens. The consumer takes the first and leaves mid-line: BSTOP <slot>
        reaches the fake at once (not on the 10 s queue poll), the rest of the line is swallowed (process.py
        ~1629-1633), no further token is yielded, and the slot is freed for the next request."""
        self.start(4, slot_cache=True, slotcards="0,0,1,1", badm2=True, multi=2, hold_second=True, rx=True)
        got, cancel, finished = [], threading.Event(), threading.Event()
        gen = self.engine.generate(list(b"leave mid line"), 64, {}, cancel)
        self.assertEqual(self.first_token(gen), ord("o"))   # the line's first token is on stream; the line's second
        slot = self.admitted()                              # is still inside the generator's BT loop
        # its first BT line went (two tokens) and the round after it is held: nothing else can reach the consumer
        self.assertEqual([l for l in self.lines() if l == f"BTW {slot}"], [f"BTW {slot}"])
        self.assertTrue(self.engine.slot_busy[slot], self.engine.slot_busy)
        cancel.set()                            # serve/handler.py:868, the client left: mid-line, after the first token

        def drain():                            # the next() resumes INSIDE the BT line: BSTOP there, rest swallowed
            for t in gen:
                if t is not None:
                    got.append(t)
            finished.set()

        th = threading.Thread(target=drain)
        th.daemon = True
        th.start()
        # mid-line is the cheap case: BSTOP goes out as the line is consumed, far under the 10 s queue poll
        self.assertTrue(until(lambda: f"BSTOP {slot}" in self.received(), 5.0), self.received())
        self.assertTrue(until(finished.is_set, 20.0), self.received())
        self.assertEqual(got, [])               # no token after the first was yielded
        self.assertEqual([l for l in self.lines() if l == f"BTW {slot}"], [f"BTW {slot}"])  # its BDONE came with no BT
        self.assertTrue(until(lambda: not self.engine.slot_busy[slot], 20.0), self.engine.slot_busy)
        self.assertEqual(self.chat("the next one")["choices"][0]["message"]["content"], REPLY)

    def test_a_cancel_during_a_held_bt_round_ends_the_slot_on_generator_close(self):
        """Cancelled with its slot mid-reply (the first BT line went, its next round held): closing the generator (what
        a disconnect does) sends BSTOP <slot> on the spot, not on the 10 s queue poll, and the slot is free for the
        next request. This is the generator-close path; the mid-line path is the test above."""
        self.start(4, slot_cache=True, slotcards="0,0,1,1", badm2=True, multi=1, hold_second=True, rx=True)
        cancel = threading.Event()
        gen = self.engine.generate(list(b"leave after the first token"), 64, {}, cancel)
        self.assertEqual(self.first_token(gen), ord("o"))   # its first BT token: the reply is on stream
        slot = self.admitted()
        # one token in, its slot is mid-reply and the round it is held on is the next one (--hold-second)
        self.assertTrue(self.engine.slot_busy[slot], self.engine.slot_busy)
        self.assertEqual([l for l in self.lines() if l == f"BTW {slot}"], [f"BTW {slot}"])
        cancel.set()                            # serve/handler.py:868, the client left
        gen.close()                             # ... and chunks.close() one line later (:869)
        self.assertTrue(until(lambda: f"BSTOP {slot}" in self.received(), 5.0), self.received())
        # BSTOP is what ends a cancelled run: the slot is free again once its BDONE "cancel" has been read
        self.assertTrue(until(lambda: not self.engine.slot_busy[slot], 20.0), self.engine.slot_busy)
        self.assertEqual(self.chat("the next one")["choices"][0]["message"]["content"], REPLY)
