"""The placement rules, pure (no engine): the rules table of brief PL1 on GPUs 2 and 3 (not 0 and 1, so a card
index used by mistake shows), every row passing `mode="owner_first"` explicitly (it pins the earlier rule); and
the L tests of brief PL2 for `load_first`, on GPUs 0, 1 and 2 as that brief numbers them.  Row 13 compares one
GPU against `ref_pick_slot` (today's rule); it goes through `pick_slot`, where the one-GPU guard makes every
mode behave as "owner_first"."""
import copy
import random
import unittest

from serve.engine.placement import Candidate, CardLoad, OWNERSHIP, Placement, place
from serve.tests.test_slot_cards import meet_of, pick_engine, ref_pick_slot


def cand(slot, gpu, held=0, occupied=False, used=0.0, owner="none"):
    return Candidate(slot=slot, gpu=gpu, held=held, occupied=occupied, used=used, owner=owner)


class Table(unittest.TestCase):
    def test_1_continues_home_gpu_free_stays_on_the_home_slot(self):
        cands = [cand(0, 2, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 3, used=0.0)]                        # GPU 3 free too: a wrong rule would move here
        self.assertEqual(place(cands, CardLoad(busy={2: 0, 3: 0}), mode="owner_first"),
                         Placement(0, 2, move=False, fresh=False))

    def test_2_continues_home_gpu_busy_moves_to_a_free_gpus_unowned_empty_slot(self):
        cands = [cand(0, 2, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 3, used=0.0)]
        self.assertEqual(place(cands, CardLoad(busy={2: 1, 3: 0}), mode="owner_first"),
                         Placement(1, 3, move=True, fresh=False))

    def test_3_a_move_never_takes_another_sessions_slot(self):
        cands = [cand(0, 2, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 3, used=0.0, owner="other")]         # GPU 3's only free slot belongs to another session
        self.assertEqual(place(cands, CardLoad(busy={2: 1, 3: 0}), mode="owner_first"),
                         Placement(0, 2, move=False, fresh=False))

    def test_4_every_gpu_busy_stays_on_the_home_slot(self):
        cands = [cand(0, 2, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 3, used=0.0)]
        self.assertEqual(place(cands, CardLoad(busy={2: 1, 3: 1}), mode="owner_first"),
                         Placement(0, 2, move=False, fresh=False))

    def test_5_on_the_move_target_an_empty_slot_comes_before_an_occupied_one(self):
        cands = [cand(0, 2, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 3, occupied=True, used=0.0),         # unowned, holds a conversation, the least recently used
                 cand(2, 3, used=9.0, owner="mine")]          # own and empty: it wins although it was used last
        self.assertEqual(place(cands, CardLoad(busy={2: 1, 3: 0}), mode="owner_first"),
                         Placement(2, 3, move=True, fresh=False))

    def test_6_fresh_goes_to_the_gpu_with_the_fewest_busy_slots(self):
        cands = [cand(0, 2), cand(1, 3)]
        self.assertEqual(place(cands, CardLoad(busy={2: 1, 3: 0}), mode="owner_first"),
                         Placement(1, 3, move=False, fresh=True))

    def test_7_fresh_all_free_tie_is_round_robin(self):
        cands = [cand(0, 2), cand(1, 3)]
        self.assertEqual(place(cands, CardLoad(busy={2: 0, 3: 0}), mode="owner_first"),
                         Placement(0, 2, move=False, fresh=True))
        self.assertEqual(place(cands, CardLoad(busy={2: 0, 3: 0}, cursor=2), mode="owner_first"),
                         Placement(1, 3, move=False, fresh=True))
        self.assertEqual(place(cands, CardLoad(busy={2: 0, 3: 0}, cursor=3), mode="owner_first"),
                         Placement(0, 2, move=False, fresh=True))

    def test_8_fresh_tie_that_is_not_all_free_is_round_robin_too(self):
        cands = [cand(0, 2), cand(1, 3)]
        self.assertEqual(place(cands, CardLoad(busy={2: 1, 3: 1}, cursor=2), mode="owner_first"),
                         Placement(1, 3, move=False, fresh=True))

    def test_9_round_robin_over_three_gpus_wraps(self):
        cands = [cand(0, 2), cand(1, 3), cand(2, 5)]
        self.assertEqual(place(cands, CardLoad(busy={2: 0, 3: 0, 5: 0}, cursor=3), mode="owner_first"),
                         Placement(2, 5, move=False, fresh=True))
        self.assertEqual(place(cands, CardLoad(busy={2: 0, 3: 0, 5: 0}, cursor=5), mode="owner_first"),
                         Placement(0, 2, move=False, fresh=True))

    def test_10_the_fresh_pool_is_the_unowned_slots_even_though_another_gpu_is_free(self):
        cands = [cand(0, 2), cand(1, 3, owner="other")]       # GPU 3 free, but only another session's slot
        # cursor 2: were GPU 3 in the pool, the round robin would hand this prompt to it; it is not
        self.assertEqual(place(cands, CardLoad(busy={2: 0, 3: 0}, cursor=2), mode="owner_first"),
                         Placement(0, 2, move=False, fresh=True))

    def test_11_no_candidates_is_nothing(self):
        self.assertIsNone(place([], CardLoad(busy={2: 0, 3: 0}), mode="owner_first"))

    def test_12_place_never_changes_the_load(self):
        cases = [([cand(0, 2, held=4, occupied=True, used=1.0, owner="mine"), cand(1, 3)], CardLoad(busy={2: 0, 3: 0})),
                 ([cand(0, 2, held=4, occupied=True, used=1.0, owner="mine"), cand(1, 3)], CardLoad(busy={2: 1, 3: 0})),
                 ([cand(0, 2, held=4, occupied=True, owner="mine")], CardLoad(busy={2: 1, 3: 1})),
                 ([cand(0, 2), cand(1, 3)], CardLoad(busy={2: 1, 3: 0})),
                 ([cand(0, 2), cand(1, 3)], CardLoad(busy={2: 0, 3: 0}, cursor=2)),
                 ([cand(0, 2), cand(1, 3), cand(2, 5)], CardLoad(busy={2: 0, 3: 0, 5: 0}, cursor=5)),
                 ([], CardLoad(busy={2: 0}, cursor=2))]
        for cands, load in cases:
            before = copy.deepcopy(load)
            place(cands, load, mode="owner_first")
            self.assertEqual(load, before, cands)

    def test_13_one_gpu_gives_exactly_todays_answer(self):
        # through pick_slot's default mode: with one GPU in play place behaves as "owner_first" whatever the mode
        rng = random.Random(20261204)
        for _ in range(500):
            n = rng.randint(1, 6)
            e = pick_engine(n, [0] * n)
            e.slot_gpu = [2] * n                              # every slot on physical GPU 2
            for b in range(n):
                e.slot_busy[b] = rng.random() < 0.35
            e.slot_used = [round(rng.random() * 5, 3) for _ in range(n)]
            held = [[rng.randint(1, 3) for _ in range(rng.randint(1, 4))]
                    if rng.random() < 0.7 else [] for _ in range(n)]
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


class LoadFirst(unittest.TestCase):
    def test_the_default_mode_is_OWNERSHIP_and_OWNERSHIP_is_load_first(self):
        self.assertEqual(OWNERSHIP, "load_first")
        cands = [cand(1, 0, occupied=True, used=3.0, owner="none"),
                 cand(2, 1, occupied=True, used=2.0, owner="other"),
                 cand(3, 1, occupied=True, used=7.0, owner="other")]   # GPU 0 busy, GPU 1 free: the modes differ
        load = CardLoad(busy={0: 1, 1: 0})
        self.assertEqual(place(cands, load), place(cands, load, mode="load_first"))
        self.assertNotEqual(place(cands, load), place(cands, load, mode="owner_first"))

    def test_L1_a_busy_card_sends_a_fresh_prompt_to_the_other_card(self):
        # the user's sentence: GPU 0 has one busy slot, GPU 1 is free and BOTH its slots hold other sessions'
        # conversations; the free GPU is taken whoever owns its slots - the LRU one (slot 2)
        cands = [cand(1, 0, occupied=True, used=3.0, owner="none"),
                 cand(2, 1, occupied=True, used=2.0, owner="other"),
                 cand(3, 1, occupied=True, used=7.0, owner="other")]
        load = CardLoad(busy={0: 1, 1: 0})
        self.assertEqual(place(cands, load, mode="load_first"), Placement(2, 1, move=False, fresh=True))
        # owner_first on the same input: the unowned-first pool is GPU 0's free slot alone, so it stays on GPU 0
        self.assertEqual(place(cands, load, mode="owner_first"), Placement(1, 0, move=False, fresh=True))

    def test_L2_a_continuing_conversation_moves_off_a_busy_card_whatever_owns_the_free_slot(self):
        cands = [cand(0, 0, held=4, occupied=True, used=1.0, owner="mine"),   # home on GPU 0, its other slot decodes
                 cand(1, 1, occupied=True, used=0.0, owner="other")]          # GPU 1 free: only another session's
        load = CardLoad(busy={0: 1, 1: 0})
        self.assertEqual(place(cands, load, mode="load_first"), Placement(1, 1, move=True, fresh=False))
        self.assertEqual(place(cands, load, mode="owner_first"), Placement(0, 0, move=False, fresh=False))

    def test_L3_on_the_move_target_ownership_then_emptiness_then_lru_pick_the_slot(self):
        home = cand(0, 0, held=4, occupied=True, used=1.0, owner="mine")
        load = CardLoad(busy={0: 1, 1: 0})
        own_before_other = place([home, cand(1, 1, occupied=True, used=9.0, owner="mine"),
                                  cand(2, 1, used=0.0, owner="other")], load, mode="load_first")
        self.assertEqual(own_before_other, Placement(1, 1, move=True, fresh=False))     # own although used last
        empty_before_occupied = place([home, cand(1, 1, occupied=True, used=0.0),
                                       cand(2, 1, used=9.0)], load, mode="load_first")
        self.assertEqual(empty_before_occupied, Placement(2, 1, move=True, fresh=False))
        least_recently_used = place([home, cand(1, 1, used=9.0), cand(2, 1, used=1.0)], load, mode="load_first")
        self.assertEqual(least_recently_used, Placement(2, 1, move=True, fresh=False))

    def test_L4_a_continuing_conversation_stays_while_its_home_gpu_is_free(self):
        cands = [cand(0, 0, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 1, used=0.0)]                        # the other GPU free with an empty unowned slot
        self.assertEqual(place(cands, CardLoad(busy={0: 0, 1: 0}), mode="load_first"),
                         Placement(0, 0, move=False, fresh=False))

    def test_L5_both_gpus_free_fresh_prompts_go_round_robin_whatever_owns_the_slots(self):
        cands = [cand(0, 0, owner="other"), cand(1, 1, owner="other")]
        self.assertEqual(place(cands, CardLoad(busy={0: 0, 1: 0}), mode="load_first"),
                         Placement(0, 0, move=False, fresh=True))
        self.assertEqual(place(cands, CardLoad(busy={0: 0, 1: 0}, cursor=0), mode="load_first"),
                         Placement(1, 1, move=False, fresh=True))
        self.assertEqual(place(cands, CardLoad(busy={0: 0, 1: 0}, cursor=1), mode="load_first"),
                         Placement(0, 0, move=False, fresh=True))

    def test_L6_a_lone_session_is_never_rotated_between_cards(self):
        cands = [cand(0, 0, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 1, used=0.0, owner="mine")]          # the only session in the pool owns both slots
        for cursor in (None, 0, 1, 0, 1, 0, 1, 0, 1, 1):      # ten continuing turns, the cursor moved between them
            self.assertEqual(place(cands, CardLoad(busy={0: 0, 1: 0}, cursor=cursor), mode="load_first"),
                             Placement(0, 0, move=False, fresh=False), cursor)

    def test_L7_every_gpu_busy_home_stays_and_fresh_goes_to_the_least_busy_gpu(self):
        cands = [cand(0, 0, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 0), cand(2, 1, owner="other")]       # each GPU has one busy slot
        load = CardLoad(busy={0: 1, 1: 1})
        self.assertEqual(place(cands, load, mode="load_first"), Placement(0, 0, move=False, fresh=False))
        fresh = [cand(1, 0), cand(2, 1)]                      # the tie is round robin
        self.assertEqual(place(fresh, load, mode="load_first"), Placement(1, 0, move=False, fresh=True))
        self.assertEqual(place(fresh, CardLoad(busy={0: 1, 1: 1}, cursor=0), mode="load_first"),
                         Placement(2, 1, move=False, fresh=True))

    def test_L8_one_gpu_load_first_and_owner_first_give_the_same_answer(self):
        rng = random.Random(20261204)                         # the inputs of PL1's test 13
        for _ in range(500):
            n = rng.randint(1, 6)
            e = pick_engine(n, [0] * n)
            for b in range(n):
                e.slot_busy[b] = rng.random() < 0.35
            e.slot_used = [round(rng.random() * 5, 3) for _ in range(n)]
            held = [[rng.randint(1, 3) for _ in range(rng.randint(1, 4))]
                    if rng.random() < 0.7 else [] for _ in range(n)]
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
            load = CardLoad(busy={2: sum(e.slot_busy)})       # every slot on physical GPU 2, as in test 13
            cands = [Candidate(slot=b, gpu=2, held=meet[b] if 0 < meet[b] < len(prompt) else 0,
                               occupied=e.slot_held[b] > 0, used=e.slot_used[b],
                               owner="mine" if session is not None and e.slot_owner.get(b) == session
                               else "none" if b not in e.slot_owner else "other")
                     for b in e.slot_order if not e.slot_busy[b]]
            first = place(cands, load, mode="load_first")
            self.assertEqual(first, place(cands, load, mode="owner_first"), state)
            expect = ref_pick_slot(e, meet, len(prompt), session)
            self.assertEqual(None if first is None else first.slot, expect, state)

    def test_L9_an_unknown_mode_raises_and_load_first_leaves_the_load_alone(self):
        with self.assertRaises(ValueError):
            place([cand(0, 0), cand(1, 1)], CardLoad(busy={0: 0, 1: 0}), mode="busy_first")
        with self.assertRaises(ValueError):                   # the mode is checked before the candidates
            place([], CardLoad(busy={0: 0}), mode="owner")
        cases = [([cand(0, 0, held=4, occupied=True, used=1.0, owner="mine"), cand(1, 1)], CardLoad(busy={0: 1, 1: 0})),
                 ([cand(0, 0, held=4, occupied=True, used=1.0, owner="mine"),
                   cand(1, 1, occupied=True, used=1.0, owner="other")], CardLoad(busy={0: 1, 1: 0})),
                 ([cand(1, 0, occupied=True, used=3.0), cand(2, 1, occupied=True, used=1.0, owner="other")],
                  CardLoad(busy={0: 1, 1: 0}, cursor=0)),
                 ([], CardLoad(busy={0: 0}, cursor=1))]
        for cands, load in cases:
            before = copy.deepcopy(load)
            place(cands, load, mode="load_first")
            self.assertEqual(load, before, cands)

    def test_L10_the_move_goes_to_the_lowest_free_gpu(self):
        cands = [cand(0, 0, held=4, occupied=True, used=1.0, owner="mine"),
                 cand(1, 1, used=0.0, owner="other"), cand(2, 2, used=0.0, owner="other")]
        self.assertEqual(place(cands, CardLoad(busy={0: 1, 1: 0, 2: 0}), mode="load_first"),
                         Placement(1, 1, move=True, fresh=False))     # GPUs 1 and 2 free: the lowest, GPU 1
        self.assertEqual(place(cands, CardLoad(busy={0: 1, 1: 1, 2: 0}), mode="load_first"),
                         Placement(2, 2, move=True, fresh=False))     # GPU 1 busy too: GPU 2

    def test_L11_the_move_target_prefers_a_slot_holding_a_start_of_the_prompt(self):
        cands = [cand(0, 0, held=100, occupied=True, used=1.0, owner="mine"),
                 cand(1, 0, used=0.0),                                # empty, unowned: the old slot key took it
                 cand(2, 1, held=150, occupied=True, used=2.0, owner="mine")]   # home: GPU 1 busy, GPU 0 free
        # slot 0 holds 100 tokens of the prompt: the move reads only the rest
        self.assertEqual(place(cands, CardLoad(busy={0: 0, 1: 1}), mode="load_first"),
                         Placement(0, 0, move=True, fresh=False))

    def test_L12_a_fresh_prompt_takes_an_unowned_slot_before_another_sessions_on_the_chosen_gpu(self):
        cands = [cand(0, 0, used=0.0, owner="other"),                 # empty and LRU: the old key would take it
                 cand(1, 0, occupied=True, used=5.0),
                 cand(2, 1, used=0.0)]                                # GPU 1 busy: GPU 0 is the least busy one
        self.assertEqual(place(cands, CardLoad(busy={0: 0, 1: 1}), mode="load_first"),
                         Placement(1, 0, move=False, fresh=True))


if __name__ == "__main__":
    unittest.main()
