"""The thinking-loop guard on a path that takes `stop_soon`: the wrap stops the engine at its own pace, so the tokens of
the window already under way are kept and the next pass extends exactly what the engine holds (a hard break throws them
away, and the slot's then-longer state matches no prompt, so only an older checkpoint can be reused)."""
import contextlib
import http.client
import io
import json
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import REASONING_CLOSE, WRAP_SOFT_MAX, Service
from serve.tests.test_budget_wrap import HardEngine, WindowEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
HEAD = "Let me see. "                   # ends on a byte the run does not repeat, so the run counts from its first token
LOOP = "0" * 400                        # one token repeated past the guard
CLOSE = REASONING_CLOSE.split("</think>")[0]      # what the thinking keeps of the close the server writes


class LoopEngine(WindowEngine):
    """A thinking that runs into one repeated token, so the loop guard is what ends it."""
    THOUGHT = HEAD + LOOP


class HardLoopEngine(LoopEngine):
    """The same engine without `stop_soon`: the guard has no soft stop to ask for."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield from WindowEngine.generate(self, ids, max_new, sampling, cancel, embeddings, session)


class DeafEngine(LoopEngine):
    """Takes `stop_soon` and never reads it: the pass runs on to the end of the window it is decoding."""
    def __init__(self, tok):
        super().__init__(tok, soft=False)


class CappingEngine(LoopEngine):
    """Records the cap of every pass, so a test can see whether the answer room capped it."""
    def __init__(self, tok, soft=True):
        super().__init__(tok, soft)
        self.caps = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        self.caps.append(max_new)
        yield from WindowEngine.generate(self, ids, max_new, sampling, cancel, embeddings, session, stop_soon)


class ShortAnswerEngine(CappingEngine):
    """An answer short enough to fit in the little room a loop near the cap leaves."""
    ANSWER = "4"


class EndsEngine(LoopEngine):
    """The run ends on its own a few tokens after the guard fires: the thinking closes itself in the soft window."""
    THOUGHT = HEAD + "0" * 256 + " ok"


class SwitchEngine(LoopEngine):
    """The run breaks a few tokens after the guard fires and the model moves to another token while still thinking: at
    the wrap `run_n` is the short new run, not the one that fired the guard."""
    THOUGHT = HEAD + "0" * 259 + "1" * 40


class BriefEngine(LoopEngine):
    """The run ends on its own and the turn ends right after it, in the same window as the guard."""
    THOUGHT = HEAD + "0" * 256
    ANSWER = "4"


class LoopSoftWrap(unittest.TestCase):
    def start(self, engine, room=0, **kw):
        tok = ByteTokenizer()
        self.tok = tok
        self.engine = engine(tok, **kw)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        # answer room 0: no thinking budget, so the loop guard is the only thing ending the thinking and the pass it runs
        # in is not one the budget caps; "auto" is the default, where nearly every thinking pass is capped
        self.svc.answer_room = room
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def chat(self, **kw):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        try:
            body = {"model": "basalt", "messages": [{"role": "user", "content": "two plus two?"}], **kw}
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            text = r.read().decode()
            return r.status, (json.loads(text) if r.status == 200 else text)
        finally:
            c.close()

    def chat_log(self, **kw):
        """The reply and everything the server printed while making it."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code, b = self.chat(**kw)
        return code, b, out.getvalue()

    def assert_extends(self):
        """Every pass after the first starts with all the engine held after the one before (gap >= 0)."""
        self.assertGreaterEqual(len(self.engine.passes), 2, "the loop closed the thinking in a second pass")
        for (_, held), (prompt, _) in zip(self.engine.passes, self.engine.passes[1:]):
            self.assertEqual(prompt[:len(held)], held, "the next prompt extends what the engine holds")

    def repeats(self, msg):
        """How many times the repeated token is in the reasoning, which was closed exactly once."""
        said = msg["reasoning_content"]
        self.assertTrue(said.startswith(HEAD) and said.endswith(CLOSE), said)
        self.assertEqual(said.count(CLOSE), 1, "one reasoning close, and no stray newline")
        self.assertNotIn("</think>", msg["content"])
        return len(said) - len(HEAD) - len(CLOSE)

    def assert_loop_wrapped_once(self, log, msg, reps):
        """One wrap: the loop's log line once, and no answer-now or budget line beside it."""
        self.assertIn(f"thinking repeated one token {reps} times, ending it", log)
        self.assertEqual(log.count("thinking repeated one token"), 1, log)
        self.assertNotIn("answer now", log)
        self.assertNotIn("budget reached", log)
        self.assertEqual(msg["reasoning_content"], HEAD + "0" * reps + CLOSE)


    def test_the_loop_wrap_stops_the_engine_softly(self):
        self.start(LoopEngine)
        code, b = self.chat(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        loop = self.svc.thinking_loop_tokens
        reps = self.repeats(msg)
        self.assertTrue(loop <= reps <= loop + WRAP_SOFT_MAX, (reps, msg["reasoning_content"]))
        self.assertGreater(reps, loop, "the window the guard fired in came out instead of being thrown away")
        self.assertEqual(msg["content"], LoopEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")

    def test_the_next_pass_extends_what_the_engine_holds(self):
        self.start(LoopEngine)
        code, b = self.chat(max_tokens=2000)
        self.assertEqual(code, 200, b)
        (_, held), (prompt, _) = self.engine.passes[0], self.engine.passes[1]
        extra = self.tok.encode(REASONING_CLOSE, parse_special=True)
        self.assertEqual(prompt, held + extra, "the next prompt is the prompt and every token the engine wrote, plus the close")
        self.assert_extends()

    def test_the_next_pass_prompt_holds_the_whole_window_the_engine_wrote(self):
        """The window the guard fired in is all in the state the next prompt extends, so none of it is read again through
        the prompt path; only the close the server writes is new."""
        self.start(LoopEngine)
        code, b = self.chat(max_tokens=2000)
        self.assertEqual(code, 200, b)
        (prompt1, held), (prompt2, _) = self.engine.passes[0], self.engine.passes[1]
        self.assertGreater(len(held) - len(prompt1), self.svc.thinking_loop_tokens, "the guard's window is in the state")
        self.assertEqual(prompt2[:len(held)], held)
        self.assertEqual(len(prompt2) - len(held), len(self.tok.encode(REASONING_CLOSE, parse_special=True)))

    def test_without_stop_soon_the_loop_wrap_is_still_hard(self):
        self.start(HardLoopEngine)
        code, b = self.chat(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], HEAD + "0" * self.svc.thinking_loop_tokens + CLOSE)
        self.assertEqual(msg["content"], HardLoopEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        (prompt1, held), (prompt2, _) = self.engine.passes[0], self.engine.passes[1]
        extra = self.tok.encode(REASONING_CLOSE, parse_special=True)
        self.assertEqual(prompt2, prompt1 + self.tok.encode(HEAD + "0" * self.svc.thinking_loop_tokens) + extra)
        self.assertGreater(len(held) - len(prompt1), len(HEAD) + self.svc.thinking_loop_tokens,
                           "the engine went on decoding the window the break cut short")
        self.assertNotEqual(held, prompt2[:len(held)], "the engine holds tokens the next prompt does not ask for")

    def test_an_engine_that_ignores_the_soft_stop_is_stopped_after_the_bound(self):
        self.start(DeafEngine)
        code, b = self.chat(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        loop = self.svc.thinking_loop_tokens
        self.assertEqual(self.repeats(msg), loop + WRAP_SOFT_MAX, "the hard fallback came at the bound")
        self.assertEqual(msg["content"], DeafEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(self.engine.passes), 2, "the thinking still closed and the answer followed")

    def test_the_log_line_is_the_loop_one_not_answer_now(self):
        self.start(LoopEngine)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code, b = self.chat(max_tokens=2000)
        self.assertEqual(code, 200, b)
        log = out.getvalue()
        self.assertIn(f"thinking repeated one token {self.repeats(b['choices'][0]['message'])} times, ending it", log)
        self.assertNotIn("answer now", log)
        self.assertNotIn("budget reached", log)

    def test_the_log_counts_the_run_that_fired_not_the_one_left_by_a_switch(self):
        """The model switches token inside the soft window and keeps thinking: the run at the wrap is the new short one,
        so the line prints the count the guard fired on (the hard break prints what it prints today: no soft stop, no
        window, `run_n` is still the run that fired)."""
        self.start(SwitchEngine)
        loop = self.svc.thinking_loop_tokens
        code, b, log = self.chat_log(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], HEAD + "0" * (loop + 3) + "1" * 2 + CLOSE, msg["reasoning_content"])
        self.assertIn(f"thinking repeated one token {loop} times, ending it", log)
        self.assertEqual(log.count("thinking repeated one token"), 1, log)
        self.assertEqual(msg["content"], SwitchEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        (_, held), (prompt, _) = self.engine.passes[0], self.engine.passes[1]
        self.assertEqual(prompt, held + self.tok.encode(REASONING_CLOSE, parse_special=True))
        self.assert_extends()

    def test_a_capped_pass_stops_the_loop_softly(self):
        """The default answer room caps the thinking pass; the loop fires far before that cap, where the soft stop is
        still valid: the engine never writes past the cap, and the window it wrote is kept."""
        self.start(CappingEngine, room="auto")
        loop = self.svc.thinking_loop_tokens
        budget = self.svc.answer_budget({}, 2000, None)       # the default room: answer space kept out of the thinking
        self.assertGreater(budget, loop + WRAP_SOFT_MAX, "the premise: the loop fires well before the pass's cap")
        code, b, log = self.chat_log(max_tokens=2000)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], budget, "the answer room capped this pass")
        msg = b["choices"][0]["message"]
        reps = self.repeats(msg)
        self.assertTrue(loop <= reps <= loop + WRAP_SOFT_MAX, (reps, msg["reasoning_content"]))
        self.assertLess(reps, budget - len(HEAD), "it stopped on the soft stop, not on the cap")
        self.assert_loop_wrapped_once(log, msg, reps)
        self.assertEqual(msg["content"], CappingEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        (_, held), (prompt, _) = self.engine.passes[0], self.engine.passes[1]
        self.assertEqual(prompt, held + self.tok.encode(REASONING_CLOSE, parse_special=True))
        self.assert_extends()

    def test_a_capped_pass_that_hits_its_cap_first_wraps_once(self):
        """The loop fires within WRAP_SOFT_MAX of the pass's cap, and the cap comes first: the two blocks after the
        engine's DONE (the capped pass's, and the soft-drained one) act once, on the loop's line."""
        self.start(CappingEngine, room="auto")
        self.engine.WINDOW = WRAP_SOFT_MAX            # a window that outlasts the room left under the cap
        loop = self.svc.thinking_loop_tokens
        cap = self.svc.answer_budget({}, 560, None)
        self.assertTrue(loop < cap <= loop + WRAP_SOFT_MAX, cap)     # the premise: the loop is at the cap
        code, b, log = self.chat_log(max_tokens=560)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], cap, "the answer room capped this pass")
        msg = b["choices"][0]["message"]
        reps = cap - len(HEAD)
        self.assertEqual(self.engine.passes[0][1], self.engine.passes[0][0] + self.tok.encode(HEAD + "0" * reps),
                         "the pass ran to the cap the budget gave it")
        self.assert_loop_wrapped_once(log, msg, reps)
        self.assertEqual(msg["content"], CappingEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        (_, held), (prompt, _) = self.engine.passes[0], self.engine.passes[1]
        self.assertEqual(prompt, held + self.tok.encode(REASONING_CLOSE, parse_special=True),
                         "one close, and nothing the engine had not already written")
        self.assert_extends()

    def test_an_uncapped_pass_wraps_the_loop_once(self):
        """No answer room, so nothing caps the pass: one wrap, one loop line, one close, and the next prompt extends."""
        self.start(CappingEngine)
        loop = self.svc.thinking_loop_tokens
        code, b, log = self.chat_log(max_tokens=2000)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], 2000, "no answer room: nothing capped the pass")
        msg = b["choices"][0]["message"]
        reps = self.repeats(msg)
        self.assertTrue(loop <= reps <= loop + WRAP_SOFT_MAX, (reps, msg["reasoning_content"]))
        self.assert_loop_wrapped_once(log, msg, reps)
        self.assertEqual(msg["content"], CappingEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        (_, held), (prompt, _) = self.engine.passes[0], self.engine.passes[1]
        self.assertEqual(prompt, held + self.tok.encode(REASONING_CLOSE, parse_special=True))
        self.assert_extends()

    def test_an_uncapped_pass_out_of_room_still_wraps_the_loop_once(self):
        """No answer room and the loop at the pass's cap, which here is the client's cap: the room a soft stop needs
        (2 * WRAP_SOFT_MAX) is not there, so the guard keeps today's hard break. The wrap is still one wrap."""
        self.start(ShortAnswerEngine)
        loop = self.svc.thinking_loop_tokens
        cap = loop + len(HEAD) + WRAP_SOFT_MAX        # 32 tokens of room left when the guard fires
        self.assertLess(cap - (loop + len(HEAD)), 2 * WRAP_SOFT_MAX, "the premise: no room for a soft stop")
        code, b, log = self.chat_log(max_tokens=cap)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assert_loop_wrapped_once(log, msg, loop)
        self.assertEqual(msg["content"], ShortAnswerEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        (prompt1, held), (prompt2, _) = self.engine.passes[0], self.engine.passes[1]
        self.assertEqual(prompt2, prompt1 + self.tok.encode(HEAD + "0" * loop)
                         + self.tok.encode(REASONING_CLOSE, parse_special=True))
        self.assertNotEqual(held, prompt2[:len(held)], "the hard break left the window in the engine, as today")

    def test_a_thinking_that_ends_in_the_soft_window_goes_on_as_one_reply(self):
        """The repeated token stops by itself before the bound: the close is the model's own, so nothing is inserted and
        the reply is the one a single pass gives."""
        self.start(EndsEngine)
        code, b = self.chat(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], EndsEngine.THOUGHT)
        self.assertEqual(msg["content"], EndsEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        (_, held), (prompt, _) = self.engine.passes[0], self.engine.passes[1]
        self.assertEqual(prompt, held, "the next pass is only what the engine holds: the server closed nothing")
        self.assert_extends()

    def test_a_turn_that_ends_in_the_soft_window_finishes_the_reply(self):
        """The end-of-turn token inside the soft window still answers and stops: the soft stop is not a wrap."""
        self.start(BriefEngine)
        self.engine.WINDOW = 32
        code, b = self.chat(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], BriefEngine.THOUGHT)
        self.assertEqual(msg["content"], BriefEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(self.engine.passes), 1, "the reply ended with the turn")


if __name__ == "__main__":
    unittest.main()
