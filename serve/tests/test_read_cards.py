"""The per-card prompt-read counters: a DONE line's 18th word (the card that ran the prompt read) summed per card
and served as /metrics' read_cards.  The fake engine's --readcard modes: "slot" names the reading slot's card (an
honest engine), "zero" names card 0 however busy card 1 is (catches a server counting its own slot instead of the
field), "none" names -1 (a request that read nothing), "multi" names -2 (a read that ran on more than one card),
"far" names card 7 (a card this engine does not have)."""
import io
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine, card_gpus, drop_read_card_facts, info_facts, read_card_path
from serve.tests import test_parallel

REAL_POPEN = subprocess.Popen          # the real one, captured before any test patches it (as test_restart_waiters)

# the fake engine prints no `read_card<card>` INFO fact, so card 1's prompt path is "unknown" (card 0 always reads)
Zeros = [{"card": 0, "gpu": 0, "reads": 0, "tokens": 0, "ms": 0.0, "prompt_path": "ready", "absent_code": None},
         {"card": 1, "gpu": 1, "reads": 0, "tokens": 0, "ms": 0.0, "prompt_path": "unknown", "absent_code": None}]
Warn2 = "[server] warning: a prompt read named card -2, which this engine does not have: not counted"
Warn7 = "[server] warning: a prompt read named card 7, which this engine does not have: not counted"


class ReadCards(unittest.TestCase):
    """The engine's per-card counters and /metrics' read_cards, over the real ProcessEngine and the fake engine."""

    # the fake-engine helpers of test_parallel (its methods, not its class: its class would run its own tests again)
    start = test_parallel.ParallelService.start
    tearDown = test_parallel.ParallelService.tearDown
    chat = test_parallel.ParallelService.chat
    get = test_parallel.ParallelService.get

    def setUp(self):
        # the harness starts the fake engine with env=None, so its records read os.environ: the runner's own GPU
        # choice must never leak into the expected records. The borrowed tearDown stays the class attribute.
        visible = mock.patch.dict(os.environ)      # restored by addCleanup, which runs after the borrowed tearDown
        visible.start()
        self.addCleanup(visible.stop)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    def two_races(self, first, second):
        """The first request still decoding when the second arrives, so one lands on each card's slot; returns the
        two finished history rows and the (distinct) slots the fake engine saw its BGENs in."""
        res, errors = {}, []

        def ask(name, text):
            try:
                res[name] = self.chat(text)
            except Exception as e:
                errors.append(repr(e))

        th = [threading.Thread(target=ask, args=(n, t)) for n, t in (("first", first), ("second", second))]
        for t in th:
            t.start()
            time.sleep(0.05)
        for t in th:
            t.join(60)
        self.assertEqual(errors, [])
        deadline = time.time() + 10
        while len(self.get("/metrics")["requests"]) < 2:
            self.assertLess(time.time(), deadline, "the history never filled")
            time.sleep(0.02)
        slots = sorted(int(x.split()[1]) for x in self.log.read_text().splitlines() if x.startswith("BGEN"))
        self.assertEqual(len(set(slots)), 2, slots)     # the slots it ran in: the finished rows do not keep them
        return self.get("/metrics")["requests"], slots

    def test_a_read_is_counted_on_the_card_its_done_named(self):
        self.start(4, slot_cache=True, slotcards="0,0,1,1", readcard="slot")
        rows, slots = self.two_races("question A LONGREPLY", "question B LONGREPLY")
        self.assertEqual(sorted(self.engine.slot_card[s] for s in slots), [0, 1], slots)   # one on each card
        stats = self.engine.read_card_stats()
        self.assertEqual([r["card"] for r in stats], [0, 1])
        self.assertEqual([r["gpu"] for r in stats], [0, 1])         # no --gpu argument: the card index stands in
        self.assertEqual(self.get("/metrics")["read_cards"], stats)   # /metrics and the engine agree, reads and tokens
        lens = sorted(r["prompt_tokens"] - (r["reused"] or 0) for r in rows)
        for rec in stats:
            self.assertEqual(rec["reads"], 1, rec)
            self.assertEqual(rec["tokens"], lens.pop(), rec)        # each card read exactly one prompt
            self.assertGreater(rec["ms"], 0)
        copy = self.engine.read_card_stats()                        # /metrics shows fresh copies, never live records
        self.assertIsNot(copy, self.engine.read_card_stats())
        self.assertIsNot(copy[0], stats[0])
        copy[0]["tokens"] = 999
        self.assertEqual(self.engine.read_card_stats(), stats)

    def test_the_done_field_decides_the_card_not_the_slots_card(self):
        self.start(4, slot_cache=True, slotcards="0,0,1,1", readcard="zero")
        rows, slots = self.two_races("question A LONGREPLY", "question B LONGREPLY")
        self.assertEqual(sorted(self.engine.slot_card[s] for s in slots), [0, 1], slots)   # one slot was on card 1,
        stats = self.engine.read_card_stats()                       # yet its DONE named card 0 for its read
        self.assertEqual(stats[1], {"card": 1, "gpu": 1, "reads": 0, "tokens": 0, "ms": 0.0,
                                    "prompt_path": "unknown", "absent_code": None})
        self.assertEqual(stats[0]["reads"], 2)
        self.assertEqual(stats[0]["tokens"], sum(r["prompt_tokens"] - (r["reused"] or 0) for r in rows))

    def test_a_request_that_read_nothing_counts_on_no_card(self):
        self.start(4, slot_cache=True, slotcards="0,0,1,1", readcard="none")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:   # -1 names no card: no warning either
            self.chat("nothing was read for this one")
            text = out.getvalue()
        self.assertNotIn("[server] warning", text)
        self.assertEqual(self.engine.read_card_stats(), Zeros)
        self.assertEqual(self.get("/metrics")["read_cards"], Zeros)

    def test_a_read_on_more_than_one_card_warns_once(self):
        self.start(4, slot_cache=True, slotcards="0,0,1,1", readcard="multi")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.chat("first multi read")
            self.chat("second multi read")
            text = out.getvalue()
        self.assertEqual(text.count(Warn2), 1, text)
        self.assertEqual(self.engine.read_card_stats(), Zeros)

    def test_a_17_word_done_names_no_card_and_reads_count_on_card_zero(self):
        # what today's engine really prints (the fake's --windows DONE): 17 words, so no read card, but a real
        # "tokens read" word - the read belongs to card 0.
        self.start(4, slot_cache=True, slotcards="0,0,1,1", windows=True)
        self.chat("an engine that reports no read card")
        row = self.get("/metrics")["requests"][0]
        stats = self.engine.read_card_stats()
        self.assertEqual(stats[0]["reads"], 1)
        self.assertEqual(stats[0]["tokens"], row["prompt_tokens"] - (row["reused"] or 0))
        self.assertEqual(stats[1], {"card": 1, "gpu": 1, "reads": 0, "tokens": 0, "ms": 0.0,
                                    "prompt_path": "unknown", "absent_code": None})

    def test_a_short_done_with_no_tokens_read_word_counts_nothing(self):
        # a fake started without --readcard and without --windows sends the older short DONE line: the server must
        # neither crash nor make up numbers - without the 15th word there is nothing to count, and both cards are
        # still there as records.
        self.start(4, slot_cache=True, slotcards="0,0,1,1")
        self.chat("an engine that reports neither a read card nor tokens read")
        self.assertEqual([r["card"] for r in self.engine.read_card_stats()], [0, 1])
        self.assertEqual(self.engine.read_card_stats(), Zeros)

    def test_an_unknown_card_warns_once_and_counts_nothing(self):
        self.start(4, slot_cache=True, slotcards="0,0,1,1", readcard="far")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.chat("first far read")
            self.chat("second far read")
            text = out.getvalue()
        self.assertEqual(text.count(Warn7), 1, text)              # it names the unknown card, once
        self.assertEqual(self.engine.read_card_stats(), Zeros)

    def test_an_engine_without_batch_slots_has_the_single_card_zero(self):
        # the lazy-engine pattern of the gpu test: no batch slots means no slot_cards, and one card, 0.  env names
        # CUDA_VISIBLE_DEVICES explicitly so the server's own environment cannot leak into the records.
        e = ProcessEngine("missing-executable", [], env={"CUDA_VISIBLE_DEVICES": ""}, lazy=True)
        e.slot_card = []
        self.assertEqual([(r["card"], r["gpu"]) for r in e._read_card_records()], [(0, 0)])
        e._rebuild_read_cards()
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            e._parse_done("DONE 5 40 7.5 100.0 stop 0 0 0 0 0 0 0 0.0 40 0 2")   # 17 words, 40 tokens read
            text = out.getvalue()
        self.assertNotIn("[server] warning", text)
        self.assertEqual(e.read_card_stats(), [{"card": 0, "gpu": 0, "reads": 1, "tokens": 40, "ms": 7.5,
                                                "prompt_path": "ready", "absent_code": None}])

    def test_the_gpus_are_the_visible_devices_entries_by_card_number(self):
        self.assertEqual(card_gpus([0, 1], "2,3"), [2, 3])
        self.assertEqual(card_gpus([0, 2], "3,5,7"), [3, 7])      # sparse cards: indexed by the CARD number
        self.assertEqual(card_gpus([1], "3,5"), [5])
        self.assertEqual(card_gpus([0, 1], ""), [0, 1])
        self.assertEqual(card_gpus([0, 1], "4"), [4, 1])          # shorter list: the rest fall back
        self.assertEqual(card_gpus([0, 1], "GPU-abc,1"), [0, 1])  # no plain number for card 0
        e = ProcessEngine("missing-executable", [], env={"CUDA_VISIBLE_DEVICES": "2,3"}, lazy=True)
        e.slot_card = [0, 0, 1, 1]
        self.assertEqual([(r["card"], r["gpu"]) for r in e._read_card_records()], [(0, 2), (1, 3)])

    def test_stats_on_an_engine_that_never_started_are_empty(self):
        self.assertEqual(ProcessEngine("missing-executable", [], lazy=True).read_card_stats(), [])   # no raise

    def test_a_read_before_the_first_engine_process_counts_and_warns_nothing(self):
        # a lazy engine parsing a DONE before any engine process started has no records to count against: the read
        # must neither be counted anywhere nor name card 0 on the console
        e = ProcessEngine("missing-executable", [], lazy=True)
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            e._parse_done("DONE 5 40 7.5 100.0 stop 0 0 0 0 0 0 0 0.0 40 0 2")   # 17 words, 40 tokens read
            text = out.getvalue()
        self.assertEqual(text, "")
        self.assertEqual(e.read_card_stats(), [])

    def test_the_records_are_rebuilt_zeroed_when_an_engine_process_starts(self):
        self.start(4, slot_cache=True, slotcards="0,0,1,1", readcard="slot")
        self.chat("one read on some card")
        self.assertEqual(sum(r["reads"] for r in self.engine.read_card_stats()), 1)
        # the borrowed start() leaves no Popen patch, so it cannot restart the fake as is: call what a start does
        self.engine._rebuild_read_cards()
        self.assertEqual(self.engine.read_card_stats(), Zeros)

    def test_a_reused_prefix_counts_only_the_tokens_the_read_added(self):
        self.start(4, reuse=True, slot_cache=True, slotcards="0,0,1,1", readcard="slot")
        text = "a prompt long enough to share a real prefix " + "x" * 300
        self.chat(text)
        self.chat(text)
        rows = self.get("/metrics")["requests"]
        self.assertEqual(len(rows), 2, rows)
        self.assertGreater(max(r["reused"] or 0 for r in rows), 0, rows)   # the second read: f[2] != f[14]
        self.assertEqual(sum(r["reads"] for r in self.engine.read_card_stats()), 2)
        self.assertEqual(sum(r["tokens"] for r in self.engine.read_card_stats()),
                         sum(r["prompt_tokens"] - (r["reused"] or 0) for r in rows))

    # ---- the per-card prompt path: `INFO read_card<card>=ready` / `=absent:<code>` shown on the read_cards records

    def two_card_engine(self):
        """A ProcessEngine object without any process: two cards, zeroed records, near-empty info."""
        e = ProcessEngine("missing-executable", [], env={"CUDA_VISIBLE_DEVICES": "0,1"}, lazy=True)
        e.slot_card = [0, 1]
        e._rebuild_read_cards()
        return e

    def test_read_card_path_answers_ready_absent_or_unknown(self):
        self.assertEqual(read_card_path(0, {}), ("ready", None))                     # card 0 reads, no fact needed
        self.assertEqual(read_card_path(0, {"read_card0": "absent:x"}), ("ready", None))   # card 0 is never absent
        self.assertEqual(read_card_path(1, {"read_card1": "ready"}), ("ready", None))
        self.assertEqual(read_card_path(1, {"read_card1": "absent:cache_too_small"}), ("absent", "cache_too_small"))
        self.assertEqual(read_card_path(1, {"read_card1": "absent:"}), ("absent", "unspecified"))
        self.assertEqual(read_card_path(1, {}), ("unknown", None))                    # an older engine prints no fact
        self.assertEqual(read_card_path(1, {"read_card1": 7}), ("unknown", None))     # info_facts makes all-digits ints
        self.assertEqual(read_card_path(1, {"read_card1": "maybe"}), ("unknown", None))
        self.assertEqual(read_card_path(2, {"read_card1": "absent:layer_split", "read_card2": "ready"}),
                         ("ready", None))                                             # card 2 reads read_card2
        self.assertEqual(read_card_path(2, {"read_card1": "ready"}), ("unknown", None))

    def test_info_facts_keeps_the_absent_colon(self):
        self.assertEqual(info_facts("INFO read_card1=absent:init_failed"), {"read_card1": "absent:init_failed"})

    def test_the_stats_say_whether_each_card_can_read_prompts(self):
        e = self.two_card_engine()
        e.info["read_card1"] = "ready"
        self.assertEqual([(r["prompt_path"], r["absent_code"]) for r in e.read_card_stats()],
                         [("ready", None), ("ready", None)])
        e.info["read_card1"] = "absent:card0_no_loan"
        stats = e.read_card_stats()
        self.assertEqual((stats[0]["prompt_path"], stats[0]["absent_code"]), ("ready", None))   # card 0 always reads
        self.assertEqual((stats[1]["prompt_path"], stats[1]["absent_code"]), ("absent", "card0_no_loan"))
        del e.info["read_card1"]
        stats = e.read_card_stats()                                                   # no fact: card 1 is unknown
        self.assertEqual([(r["prompt_path"], r["absent_code"]) for r in stats], [("ready", None), ("unknown", None)])

    def test_the_prompt_path_fields_are_on_the_copies_and_move_no_counter(self):
        e = self.two_card_engine()
        e._parse_done("DONE 5 40 7.5 100.0 stop 0 0 0 0 0 0 0 0.0 40 0 2 1")      # 18 words: card 1 read 40 tokens
        e.info["read_card1"] = "ready"
        stats = e.read_card_stats()
        for rec in e.read_cards:                                    # the STORED records stay as they were: the two
            self.assertNotIn("prompt_path", rec)                    # fields are added to the copies, never stored
            self.assertNotIn("absent_code", rec)
        self.assertEqual([r["reads"] for r in stats], [0, 1])
        self.assertEqual([r["tokens"] for r in stats], [0, 40])
        self.assertEqual([r["ms"] for r in stats], [0.0, 7.5])
        self.assertEqual([(r["prompt_path"], r["absent_code"]) for r in stats], [("ready", None), ("ready", None)])

    def test_drop_read_card_facts_removes_only_the_per_card_paths(self):
        info = {"read_card1": "ready", "read_card12": "absent:x", "read_cards": 3, "read_card": 0,
                "read_card1x": "y", "read_card²": "superscript", "slot_cache": 1, "version": None}
        drop_read_card_facts(info)
        self.assertEqual(info, {"read_cards": 3, "read_card": 0, "read_card1x": "y", "read_card²": "superscript",
                                "slot_cache": 1, "version": None})

    def test_a_restart_forgets_the_dying_process_prompt_path(self):
        # an older binary prints no read_card fact: the fact the DYING process printed must not merge back. The fake
        # stays the engine for the restart: Popen is patched for the rest of the test, as test_restart_waiters does.
        self.start(4, slot_cache=True, slotcards="0,0,1,1", readcard="slot")
        script = Path(self.tmp.name) / "fake_engine.py"
        patch = mock.patch.object(subprocess, "Popen",
                                  lambda cmd, **kw: REAL_POPEN([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)
        self.engine.info["read_card1"] = "ready"                     # as an engine that printed the fact
        self.assertEqual(self.engine.read_card_stats()[1]["prompt_path"], "ready")
        self.engine.proc.kill()                                      # the process dies, as a crash ends it
        self.engine.proc.wait(timeout=10)
        self.engine.restart()                                        # the fake restarts and prints no read_card fact
        self.assertNotIn("read_card1", self.engine.info)             # the dying process's fact did not merge back
        self.assertEqual(self.engine.read_card_stats(), Zeros)       # card 1: unknown again, and the counts are zero


if __name__ == "__main__":
    unittest.main()
