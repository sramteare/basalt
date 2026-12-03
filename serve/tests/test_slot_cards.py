"""Pool mode: which GPU card each batch slot runs on.  A new session goes to the less busy card, a returning
conversation stays where its K/V sits.  The engine says the cards on its INFO line (`slot_cards=0,0,1,1`)."""
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine, slot_cards_of
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"

# A fake engine: prints batch_slots=4 and (when given --info) one more INFO fact, then idles on stdin for QUIT.
FAKE_CARDS = r'''import sys
extra = sys.argv[sys.argv.index("--info") + 1] if "--info" in sys.argv else ""
print("INFO batch_slots=4" + ((" " + extra) if extra else ""), flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("QUIT"):
        break
'''


def pick_engine(n, cards):
    """A ProcessEngine holding just the state pick_slot reads, with no process started."""
    e = ProcessEngine.__new__(ProcessEngine)
    e.batch = n
    e.slot_order = list(range(n))
    e.slot_busy = [False] * n
    e.slot_held = [0] * n
    e.slot_used = [0.0] * n
    e.slot_owner = {}
    e.slot_thread = [None] * n
    e.slot_card = list(cards)
    return e


def ref_pick_slot(e, meet, size, session=None):
    """Today's pick_slot rule, hard-coded (no card in its tie-break): what a one-GPU engine's default-mode
    `pick_slot` must match (the one-GPU guard makes place behave as "owner_first"); with the engine's default
    "load_first" on more than one GPU it is NOT verbatim any more (g3 F2)."""
    free = [b for b in e.slot_order if not e.slot_busy[b]]
    if not free:
        return None

    def held_prefix(b):
        return meet[b] if 0 < meet[b] < size else 0

    def best(pool):
        top = max(pool, key=held_prefix)
        return top if held_prefix(top) > 0 else min(pool, key=lambda b: (e.slot_held[b] > 0, e.slot_used[b]))

    mine = [b for b in free if session is not None and e.slot_owner.get(b) == session]
    if mine:
        top = best(mine)
        if held_prefix(top) > 0:
            return top
    unowned = [b for b in free if b not in e.slot_owner]
    if unowned:
        return best(unowned)
    return best(mine or free)


def meet_of(held, prompt):
    """What each slot's idle conversation covers of the prompt (as the engine's PMATCH says)."""
    return [len(h) if h and len(h) < len(prompt) and prompt[:len(h)] == h else 0 for h in held]


class Cards(unittest.TestCase):
    def test_slot_cards_of_parses_and_refuses(self):
        self.assertEqual(slot_cards_of(None, 3), [0, 0, 0])              # absent: every slot on card 0
        self.assertEqual(slot_cards_of(None, 0), [])                     # a solo engine has no slots
        self.assertEqual(slot_cards_of(0, 1), [0])                       # an int is a single slot
        self.assertEqual(slot_cards_of("0,0,1,1", 4), [0, 0, 1, 1])
        with self.assertRaises(ValueError) as cm:
            slot_cards_of("0,1,1", 4)
        self.assertIn("slot_cards=0,1,1 names 3 cards for 4 batch slots", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            slot_cards_of("0,x,1,1", 4)
        self.assertIn('slot_cards=0,x,1,1: "x" is not a card number', str(cm.exception))
        for bad, batch in (("-1,0", 2), ("0,,1,1", 4)):
            with self.assertRaises(ValueError) as cm:
                slot_cards_of(bad, batch)
            self.assertIn("slot_cards", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            slot_cards_of("\u00b2,0", 2)                     # a non-ASCII digit: not a card number, not an int() crash
        self.assertIn("is not a card number", str(cm.exception))

    def test_absent_slot_cards_behaves_exactly_as_today(self):
        rng = random.Random(20261126)
        for _ in range(60):
            n = rng.randint(1, 5)
            e = pick_engine(n, [0] * n)
            for b in range(n):
                e.slot_busy[b] = rng.random() < 0.35
            e.slot_used = [round(rng.random() * 5, 3) for _ in range(n)]
            held = [[rng.randint(1, 3) for _ in range(rng.randint(1, 4))] if rng.random() < 0.7 else [] for _ in range(n)]
            e.slot_held = [len(h) for h in held]
            pool = [h for h in held if h]
            if pool and rng.random() < 0.6:
                prompt = rng.choice(pool) + [rng.randint(1, 3) for _ in range(rng.randint(1, 3))]
            else:
                prompt = [rng.randint(1, 3) for _ in range(rng.randint(1, 4))]
            e.slot_owner = {b: ("me" if rng.random() < 0.6 else "other") for b in range(n) if rng.random() < 0.45}
            meet = meet_of(held, prompt)
            session = "me" if rng.random() < 0.8 else None
            state = (n, list(e.slot_busy), e.slot_held, e.slot_used, dict(e.slot_owner), meet, prompt, session)
            self.assertEqual(e.pick_slot(meet, len(prompt), session),
                             ref_pick_slot(e, meet, len(prompt), session), state)

    def test_new_sessions_alternate_across_the_two_cards(self):
        e = pick_engine(4, [0, 0, 1, 1])
        slots, cards = [], []
        for i in range(4):
            session = f"s{i}"
            slot = e.pick_slot([0, 0, 0, 0], 8, session)
            self.assertIsNotNone(slot)
            e.claim_slot(slot, session)                 # as the real admission binds the slot
            e.slot_busy[slot] = True                    # and keeps it busy for its run
            e.slot_used[slot] = i + 1
            slots.append(slot)
            cards.append(e.slot_card[slot])
        self.assertEqual(len(set(slots)), 4, slots)     # four different slots
        self.assertEqual(cards, [0, 1, 0, 1])           # the cards alternate, not one card then the other
        self.assertNotEqual(cards, [0, 0, 1, 1])

    def test_a_returning_session_moves_off_its_busy_card(self):
        e = pick_engine(4, [0, 0, 1, 1])
        e.slot_busy = [False, True, False, False]       # slot 0 free (its own), slot 1 (card 0) busy, card 1 empty
        e.slot_owner = {0: "A"}
        e.slot_held = [4, 0, 0, 0]                      # slot 0 holds a prefix of A's next turn
        e.slot_used = [1.0, 2.0, 0.0, 0.0]
        prompt = list(range(10))
        meet = [4, 0, 0, 0]                             # slot 0 covers 4 of 10 tokens: a prefix, not the whole prompt
        placed = e.pick_placement(meet, len(prompt), "A")          # card 0 busy, card 1 free: the conversation moves
        self.assertEqual(placed.slot, 2)
        self.assertTrue(placed.move)

    def test_a_busy_card_sends_the_next_request_to_the_other_card(self):
        e = pick_engine(4, [0, 0, 1, 1])
        e.slot_busy = [False, True, False, False]       # one slot of card 0 is busy, card 1 free
        e.slot_owner = {2: "X", 3: "Y"}                 # card 1's two slots are owned by other sessions
        e.slot_held = [0, 0, 3, 2]                      # and both hold a conversation
        e.slot_used = [0.0, 0.0, 5.0, 1.0]
        placed = e.pick_placement([0, 0, 0, 0], 8, "new")     # a fresh prompt from a new session
        self.assertEqual(placed.slot, 3)                  # card 0 busy: it goes to card 1, the least recently used
        self.assertEqual(e.slot_card[placed.slot], 1)
        self.assertTrue(placed.fresh)

    def test_a_returning_session_stays_on_its_own_card_while_it_is_free(self):
        e = pick_engine(4, [0, 0, 1, 1])
        e.slot_busy = [False, False, False, False]      # its card free: nothing moves, as the K/V sits there
        e.slot_owner = {0: "A"}
        e.slot_held = [4, 0, 0, 0]
        e.slot_used = [1.0, 2.0, 0.0, 0.0]
        prompt = list(range(10))
        meet = [4, 0, 0, 0]
        placed = e.pick_placement(meet, len(prompt), "A")
        self.assertEqual(placed.slot, 0)
        self.assertFalse(placed.move)

    def test_the_round_robin_advances_at_the_claim_not_at_the_pick(self):
        e = pick_engine(4, [0, 0, 1, 1])
        first = e.pick_placement([0, 0, 0, 0], 8, "s0")
        self.assertEqual(first.slot, 0)
        self.assertEqual(e.pick_slot([0, 0, 0, 0], 8, "s0"), first.slot)   # nothing claimed: the same slot...
        self.assertIsNone(e.card_load.cursor)                           # ... and no claim, so no cursor either
        e.claim_slot(first.slot, "s0", first)         # a claim with its own fresh placement gives card 0 over...
        self.assertEqual(e.card_load.cursor, 0)       # ... the cursor now sits on card 0's GPU...
        self.assertEqual(e.pick_slot([0, 0, 0, 0], 8, "s1"), 2)        # ... so this fresh prompt goes to card 1

    def test_a_pick_never_claimed_does_not_move_the_cursor(self):
        e = pick_engine(4, [0, 0, 1, 1])
        first = e.pick_placement([0, 0, 0, 0], 8, "s0")     # a pick no one claims: its placement goes unused
        e.claim_slot(first.slot, "s0")                      # the same slot claimed with no placement
        self.assertIsNone(e.card_load.cursor)               # the round robin does not move...
        nxt = e.pick_slot([0, 0, 0, 0], 8, "s1")
        self.assertEqual(e.slot_card[nxt], 0)               # ... and the next fresh prompt still starts on card 0

    def test_a_placement_of_another_slot_does_not_move_the_cursor(self):
        e = pick_engine(4, [0, 0, 1, 1])
        first = e.pick_placement([0, 0, 0, 0], 8, "s0")     # a fresh placement naming slot 0, card 0's GPU
        self.assertTrue(first.fresh)
        e.claim_slot(2, "s0", first)                        # slot 2 claimed with slot 0's placement
        self.assertIsNone(e.card_load.cursor)               # another slot's placement moves nothing

    def test_a_claim_of_a_moved_conversation_does_not_move_the_cursor(self):
        e = pick_engine(4, [0, 0, 1, 1])
        e.slot_busy = [False, True, False, False]       # slot 1 (card 0) busy, card 1 empty
        e.slot_owner = {0: "A"}
        e.slot_held = [4, 0, 0, 0]                      # slot 0 holds a prefix of A's next turn
        e.slot_used = [1.0, 2.0, 0.0, 0.0]
        meet = [4, 0, 0, 0]
        moved = e.pick_placement(meet, 10, "A")         # rule A moved the conversation to card 1, rule B placed nothing
        self.assertTrue(moved.move)
        self.assertFalse(moved.fresh)
        e.claim_slot(moved.slot, "A", moved)            # its own placement, claimed by its own caller
        self.assertIsNone(e.card_load.cursor)           # a fresh prompt still starts on the round robin's GPU

    def test_fresh_prompts_follow_the_gpu_number_not_the_card_order(self):
        e = pick_engine(4, [0, 0, 1, 1])
        e.slot_gpu = [3, 3, 2, 2]                       # the card order and the GPU order differ
        slot = e.pick_slot([0, 0, 0, 0], 8, "s0")
        self.assertEqual(slot, 2)                       # GPU 2 is the lower GPU: fresh prompts start on card 1
        e.claim_slot(slot, "s0")
        e.slot_busy[slot] = True
        self.assertEqual(e.pick_slot([0, 0, 0, 0], 8, "s1"), 0)        # GPU 2 busy now: the next goes to GPU 3

    def test_a_card_filter_leaves_a_refused_card_out_of_the_pick(self):
        """`exclude_cards` (the GPU ids to skip, as a card that refused the prompt) keeps that card out of the pick;
        empty/None is the unchanged pick, and excluding every card's GPU makes the pick return None (the wait)."""
        e = pick_engine(4, [0, 0, 1, 1])
        self.assertEqual(e.slot_card[e.pick_placement([0, 0, 0, 0], 8, "s").slot], 0)                       # default
        self.assertEqual(e.slot_card[e.pick_placement([0, 0, 0, 0], 8, "s", exclude_cards=set()).slot], 0)   # empty
        self.assertEqual(e.slot_card[e.pick_placement([0, 0, 0, 0], 8, "s", exclude_cards={0}).slot], 1)     # card 0 out
        self.assertEqual(e.slot_card[e.pick_placement([0, 0, 0, 0], 8, "s", exclude_cards={1}).slot], 0)     # card 1 out
        self.assertIsNone(e.pick_placement([0, 0, 0, 0], 8, "s", exclude_cards={0, 1}))                      # all out

    def start_engine(self, info):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_engine.py"
        script.write_text(FAKE_CARDS, encoding="utf-8")
        real = subprocess.Popen
        args = ["--info", info] if info else []
        with mock.patch.object(subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            return ProcessEngine("basalt", args)

    def test_a_started_engine_reads_its_slot_cards(self):
        engine = self.start_engine("slot_cards=0,0,1,1")
        self.addCleanup(engine.close)
        self.assertEqual(engine.slot_card, [0, 0, 1, 1])
        self.assertEqual([r["card"] for r in engine.slot_view()], [0, 0, 1, 1])

    def test_an_engine_that_says_nothing_is_all_card_zero(self):
        engine = self.start_engine(None)
        self.addCleanup(engine.close)
        self.assertEqual(engine.slot_card, [0, 0, 0, 0])
        self.assertFalse(any("card" in r for r in engine.slot_view()))

    def test_a_bad_slot_cards_refuses_the_start(self):
        for bad in ("slot_cards=0,1,1", "slot_cards=0,x,1,1"):
            with self.assertRaises(EngineStartError) as cm:
                self.start_engine(bad)
            self.assertIn("slot_cards", str(cm.exception))


class SlotTable(unittest.TestCase):
    class Engine:
        def __init__(self, view):
            self.view, self.batch, self.max_context = view, len(view), 4096

        def slot_view(self):
            return [dict(v) for v in self.view]

    def rows(self, view):
        tok = ByteTokenizer()
        svc = Service(self.Engine(view), tok, ChatTemplate.from_file(TEMPLATE))
        return svc.slot_table()[0]

    def test_rows_carry_the_card_only_when_there_are_two(self):
        rows = self.rows([{"owner": None, "held": 5}, {"owner": None, "held": 7}])
        self.assertEqual(len(rows), 2)
        self.assertFalse(any("card" in r for r in rows))
        rows = self.rows([{"owner": None, "held": 5, "card": 0}, {"owner": None, "held": 7, "card": 1}])
        self.assertEqual([r["card"] for r in rows], [0, 1])


if __name__ == "__main__":
    unittest.main()
