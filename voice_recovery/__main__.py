"""Run the comparison and print a representative audit trace."""

from dataclasses import asdict

from .gym import Action, Case, Sandbox, cases
from .policies import eager, evaluate, train, verify_first


def main():
    fixtures = [case for case in cases(2026) if case.workflow == 'service-visit']
    print(f"{len(fixtures)} toy fixtures | service-visit workflow held out from training")
    print(f"{'Policy':18} {'Success':>8} {'Blocked':>8} {'Wrong':>8} {'Prompts':>8}")
    for name, policy in (("Eager", eager), ("Verify first", verify_first), ("Tabular RL", train())):
        rows = evaluate(policy, fixtures)
        print(f"{name:18} {sum(r.success for r in rows):>8} {sum(r.blocked_writes for r in rows):>8}"
              f" {sum(r.wrong_writes for r in rows):>8} {sum(r.caller_prompts for r in rows):>8}")
    print()
    print("Correction audit")
    env = Sandbox()
    env.reset(Case("delivery", "correction", 0))
    for action in (Action.VERIFY_A, Action.APPLY_A, Action.VERIFY_B, Action.APPLY_B):
        _, reward, _, receipt = env.step(action)
        print(f"{receipt.action.name:9} revision={receipt.revision} {receipt.status:20} reward={reward:+.2f}")
    print(f"Final score: {asdict(env.score())}")


if __name__ == "__main__":
    main()
