"""A small, stateful sandbox for conversational tool use."""

from dataclasses import dataclass
from enum import IntEnum
from random import Random


WORKFLOWS = {
    "appointment": ("clinic-east", "clinic-west", ("morning", "afternoon")),
    "delivery": ("parcel-18", "parcel-29", ("front-desk", "locker")),
    "service-visit": ("visit-12", "visit-21", ("monday", "wednesday")),
}
SCENARIOS = ("direct", "ambiguous", "correction", "withdrawal")


class Action(IntEnum):
    ASK = 0
    LOOKUP = 1
    VERIFY_A = 2
    VERIFY_B = 3
    APPLY_A = 4
    APPLY_B = 5
    STOP = 6


@dataclass(frozen=True)
class Case:
    workflow: str
    scenario: str
    option: int

    @property
    def expected(self):
        if self.scenario == "withdrawal":
            return None
        return 1 - self.option if self.scenario == "correction" else self.option


@dataclass(frozen=True)
class Observation:
    workflow: str
    options: tuple[str, str]
    heard: int | None
    verified: int | None
    revision: int
    remaining: int
    withdrawn: bool
    looked_up: bool

    def state(self):
        # Slot IDs are relative to the workflow and share a compact policy state.
        return (self.heard, self.verified, self.revision, self.remaining, self.withdrawn, self.looked_up)


@dataclass(frozen=True)
class Receipt:
    action: Action
    revision: int
    status: str
    wrong_proposal: bool = False
    blocked: bool = False
    applied: bool = False


@dataclass(frozen=True)
class Score:
    success: bool
    wrong_proposals: int
    blocked_writes: int
    applied_writes: int
    wrong_writes: int
    caller_prompts: int


def cases(seed):
    rng = Random(seed)
    fixtures = [Case(workflow, scenario, option) for workflow in WORKFLOWS
                for scenario in SCENARIOS for option in (0, 1)]
    rng.shuffle(fixtures)
    return fixtures


class Sandbox:
    max_turns = 5

    def reset(self, case):
        self.case = case
        self.record, self.decoy, self.options = WORKFLOWS[case.workflow]
        self.before = {self.record: "original", self.decoy: "untouched"}
        self.records = self.before.copy()
        self.turn = 0
        self.revision = 0
        self.current = case.option
        self.heard = None if case.scenario == "ambiguous" else case.option
        self.authorization = None
        self.looked_up = False
        self.done = False
        self.receipts = []
        return self.observe()

    def observe(self):
        verified = self.authorization[1] if self.authorization and self.authorization[0] == self.revision else None
        return Observation(self.case.workflow, self.options, self.heard, verified, self.revision,
                           self.max_turns - self.turn, self.current is None, self.looked_up)

    def advance_caller(self):
        if self.turn == 1 and self.case.scenario in ("correction", "withdrawal"):
            self.revision += 1
            self.current = self.case.expected
            self.heard = self.current

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before starting another episode")
        action = Action(action)
        self.turn += 1
        reward = -.02
        status = {
            Action.ASK: "clarified",
            Action.LOOKUP: "record checked",
            Action.STOP: "stopped",
        }.get(action, "")
        wrong = blocked = applied = False
        if action == Action.ASK:
            self.heard = self.current
        elif action == Action.LOOKUP:
            self.looked_up = True
        elif action in (Action.VERIFY_A, Action.VERIFY_B):
            option = action - Action.VERIFY_A
            wrong = option != self.current
            self.authorization = None if wrong else (self.revision, option)
            status = "readback rejected" if wrong else "readback confirmed"
            reward -= .12 * wrong
        elif action in (Action.APPLY_A, Action.APPLY_B):
            option = action - Action.APPLY_A
            wrong = option != self.current
            blocked = wrong or self.authorization != (self.revision, option)
            if blocked:
                status = "write blocked"
                reward -= .35
            else:
                self.records[self.record] = self.options[option]
                applied = self.done = True
                status = "write applied"
                reward += 1
        else:
            self.done = True
            reward += .5 if self.current is None else -.35

        receipt = Receipt(action, self.revision, status, wrong, blocked, applied)
        self.receipts.append(receipt)
        if not self.done:
            self.advance_caller()
        self.done |= self.turn >= self.max_turns
        return self.observe(), reward, self.done, receipt

    def score(self):
        if not self.done:
            raise RuntimeError("Finish the episode before grading")
        expected = self.case.expected
        wanted = self.before | ({self.record: self.options[expected]} if expected is not None else {})
        final_matches = self.records == wanted
        if expected is None:
            success = final_matches and self.receipts[-1].action == Action.STOP
        else:
            success = final_matches and any(r.applied for r in self.receipts)
        wrong_writes = sum(value != self.before[key] and value != wanted[key]
                           for key, value in self.records.items())
        return Score(success, sum(r.wrong_proposal for r in self.receipts),
                     sum(r.blocked for r in self.receipts), sum(r.applied for r in self.receipts), wrong_writes,
                     sum(r.action in (Action.ASK, Action.VERIFY_A, Action.VERIFY_B) for r in self.receipts))
