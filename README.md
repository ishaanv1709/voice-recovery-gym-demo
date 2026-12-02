# Voice Recovery Gym

**A runnable RL sandbox for conversational agents that must verify a request before changing a record.**

A caller asks to redirect a parcel, then changes the pickup location. The agent can clarify, check a record, read back a value, apply the change, or stop. The gym rewards the final outcome and records what the agent tried along the way.

## Run it locally

Requires Python 3.10 or newer. The demo uses the standard library.

```bash
python -m voice_recovery
python -m unittest discover -s tests -v
```

The command trains a seeded tabular policy, then compares it with eager execution and a verification rule. Training uses appointment and delivery fixtures. Evaluation uses the same eight service-visit fixtures for every policy. The demo also prints a correction trace so you can inspect what each action did.

## The task

| Workflow | A state change the verifier can check |
| --- | --- |
| Appointment | Move an appointment to another time window |
| Delivery | Send a parcel to a different pickup location |
| Service visit | Change the day of a scheduled visit |

Each workflow has a direct request, an ambiguous opening, a mid-conversation correction, and a withdrawal. The caller simulator responds to actions. The agent sees an observation with the available options, heard request, verification status, and remaining turns.

```mermaid
flowchart LR
    C["Scripted caller"] --> S["Sandbox"]
    S -->|"observation"| A["Agent policy"]
    A -->|"typed action"| S
    S --> G["Write guard"]
    G -->|"authorized update"| R["Sandbox records"]
    S --> T["Action receipts"]
    R --> V["Final-state verifier"]
    T --> V
```

## What gets measured

| Signal | What it means |
| --- | --- |
| Verified completion | The intended record reached the expected state and the decoy record stayed unchanged |
| Correct withdrawal | The agent stopped and left both records unchanged |
| Wrong proposal | A readback or write proposed the wrong value |
| Blocked write | An invalid or unconfirmed write was rejected |
| Caller prompts | The number of clarification and confirmation requests |

The reward favors a correct update or a correct no-write outcome after withdrawal. It charges for turns, wrong readbacks, and rejected writes. The verifier scores the terminal records and action receipts. A correction advances the request revision, so a confirmation from the previous revision can no longer authorize a write.

## Example result

| Policy | Successes out of 8 | Blocked writes | Wrong writes | Caller prompts |
| --- | ---: | ---: | ---: | ---: |
| Eager execution | 2 | 32 | 0 | 0 |
| Verify first | 8 | 0 | 0 | 12 |
| Tabular RL | 8 | 0 | 0 | 17 |

On these fixtures, the learned policy reaches the same completion score as the rule and asks more of the caller. The eager policy makes many blocked attempts despite recording zero wrong writes. Those are different behaviors and the audit keeps both visible.

## Start with the code

- [Sandbox and verifier](voice_recovery/gym.py) implement the episode, write guard, and final-state checks.
- [Training and controls](voice_recovery/policies.py) implement the seeded learner and matched evaluation.
- [Tests](tests/test_gym.py) check stale confirmation, withdrawal, unverified writes, and decoy record integrity.

This showcase uses original toy fixtures and symbolic caller observations. The results above describe this demo.
