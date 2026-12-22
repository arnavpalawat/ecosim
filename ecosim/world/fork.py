"""Session fork (micro-phase 1.5): resume a recorded session at step k by replaying its first k actions.

    r = await resume(browser, start_url, actions, store=None, expect_hashes=None)   # -> ReplayResult
    try: ... r.page, r.obs ...
    finally: await r.page.close()

Replay, not browser-state snapshots: 1.2 makes a fresh page deterministic, and ``read`` -> ``execute`` is the same
loop the shopper runs, so replaying the same actions on the same page version lands on the same observation.

Contract
--------
* Fresh context at ``start_url``; for each action: ``read`` the page, check the hash if one was given, ``execute``.
* ``expect_hashes[i]`` is the recorded ``obs_hash`` the shopper saw *before* action i. On a different page version
  hashes differ from the first exposure on, so the caller passes hashes only for the prefix it expects to match
  (a shorter list checks only that prefix; a list of ``len(actions) + 1`` also checks the final observation).
* Element ids are the contract. An action the new page refuses (``IllegalAction``: target removed, not in view,
  option gone; ``StaleObservation``), or one the page refused while acting (``StepInfo.error``), raises
  ``ReplayDiverged``. Nothing is ever skipped.
* On any error the page is closed before the exception leaves; on success the caller owns and closes it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ecosim.config.action_config import LEAVE, Action, IllegalAction, StaleObservation
from ecosim.world.page_reader import Observation, read
from ecosim.world.transitions import StepInfo, execute

__all__ = ["resume", "ReplayResult", "ReplayDiverged"]


class ReplayDiverged(Exception):
    """The replay left the recorded path at ``step`` (0-based; the step that was about to run).

    ``expected``/``got`` are the recorded and replayed ``obs_hash`` for a hash mismatch; for an action the page would
    not accept, ``expected`` is the action and ``got`` the reason.
    """

    def __init__(self, step: int, expected, got, reason: str | None = None):
        self.step, self.expected, self.got, self.reason = step, expected, got, reason
        super().__init__(f"replay diverged at step {step}: " + (reason or f"expected {expected}, got {got}"))


@dataclass
class ReplayResult:
    page: object              # the open PageHandle: the caller closes it
    obs: Observation          # the observation after the last replayed action (or at start_url for none)
    steps: list               # StepInfo per replayed action
    hashes: list              # obs_hash seen before each action, then the final one: len(actions) + 1 entries


async def resume(browser, start_url: str, actions, *, store=None, expect_hashes=None) -> ReplayResult:
    actions = list(actions)
    expect = None if expect_hashes is None else list(expect_hashes)
    if expect is not None and len(expect) > len(actions) + 1:
        raise ValueError("expect_hashes is longer than actions + 1")
    page = await browser.open_page(start_url)
    try:
        obs = await read(page)
        hashes = [obs.obs_hash]
        steps: list[StepInfo] = []
        for i, action in enumerate(actions):
            _check(expect, i, obs.obs_hash)
            if not isinstance(action, Action):
                raise TypeError(f"step {i}: expected an Action, got {type(action).__name__}")
            if action.type == LEAVE:
                raise ReplayDiverged(i, action, "leave", f"step {i}: a recorded prefix cannot contain leave")
            try:
                res = await execute(page, action, obs, store=store)
            except (IllegalAction, StaleObservation) as e:
                raise ReplayDiverged(i, action, str(e), f"{action.type} not possible on the replay page: {e}") from e
            if res.info.error:
                raise ReplayDiverged(i, action, res.info.error, f"{action.type} failed on the replay page: {res.info.error}")
            steps.append(res.info)
            obs = res.obs
            hashes.append(obs.obs_hash)
        _check(expect, len(actions), obs.obs_hash)
        return ReplayResult(page=page, obs=obs, steps=steps, hashes=hashes)
    except BaseException:
        await page.close()
        raise


def _check(expect, i: int, got: str) -> None:
    if expect is not None and i < len(expect) and expect[i] != got:
        raise ReplayDiverged(i, expect[i], got)
