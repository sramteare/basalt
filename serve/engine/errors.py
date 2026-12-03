"""Errors raised for a request by the engine process and the server."""
from __future__ import annotations

# The ERR codes the engine gives a machine-readable form: `ERR <code> key=N ...: <message>`
ERR_CODES = ("context_overflow", "context_no_room", "context_no_room_card")


def split_err(text: str) -> tuple[str | None, dict[str, int], str]:
    """(code, fields, message) of an ERR text (the line without `ERR `): the code and integer fields of a coded error,
    else (None, {}, text)."""
    head, sep, message = text.partition(": ")
    words = head.split()
    if sep and len(words) > 1 and words[0] in ERR_CODES:
        fields = {}
        for w in words[1:]:
            k, _, v = w.partition("=")
            if not v.lstrip("-").isdigit():
                return None, {}, text
            fields[k] = int(v)
        return words[0], fields, message
    return None, {}, text


class EngineDied(RuntimeError):
    """The engine process ended mid-request."""


class EngineStartError(EngineDied):
    """The engine ended before READY; the message is its error lines, else its last log line."""

    def __init__(self, message: str, log: str | None = None):
        super().__init__(message)
        self.log = log


class EngineStarting(RuntimeError):
    """The engine has not said READY yet, so there is no context size to plan with (a 503)."""


class ModelBusy(RuntimeError):
    """A model control was refused because requests are active or queued."""


class EngineSilent(EngineDied):
    """The engine was silent too long (or ignored a STOP) and the server ended it; the next request restarts it."""


class EngineError(ValueError):
    """The engine failed a request for a reason of its own (a CUDA error, a timed-out device wait): a 500, not the
    request's fault. A ValueError, so every path that ends a request on the engine's ERR line still does."""


class NoRoomCard(EngineError):
    """A card refused a prompt even after parking its idle conversations (`ERR context_no_room_card`): the card's free
    VRAM cannot hold this prompt now. The BGEN loop gives the slot back and re-picks another card; it reaches a
    handler only if it escapes. An EngineError (a ValueError) so a mid-stream failure is covered by the stream paths'
    existing error event, but the handler answers a non-streamed one with a 503, not the EngineError 500."""

    def __init__(self, card: int | None, message: str):
        super().__init__(message)
        self.card = card


class NoRoomAnyCard(EngineError):
    """Every GPU card refused the prompt in turn, over a bounded number of rounds: no card's free VRAM holds it now.
    A 503, not a 500: it is not the engine's fault and may fit once other requests free memory. An EngineError (a
    ValueError) so a mid-stream failure surfaces as the stream's error event; the handler keeps a non-streamed one at
    503 with a clause before the EngineError/ValueError ones."""


class ClientGone(Exception):
    """The client left while its request waited for its model's turn."""


class EngineStuck(RuntimeError):
    """The engine survived QUIT, terminate and kill."""


class WakeBlocked(RuntimeError):
    """A sleeping engine cannot wake yet: the VRAM its state needs is not free. The engine is untouched and stays asleep."""


class GpuBusy(RuntimeError):
    """The model is unloaded and free VRAM is below min_free_vram_mib, so the engine is not started."""
