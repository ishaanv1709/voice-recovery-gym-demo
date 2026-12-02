import unittest

from voice_recovery.gym import Action, Case, Sandbox, WORKFLOWS, cases
from voice_recovery.policies import eager, evaluate, train, verify_first


class SandboxTests(unittest.TestCase):
    def test_revision_invalidates_prior_confirmation(self):
        env = Sandbox()
        env.reset(Case("delivery", "correction", 0))
        obs, _, _, confirmation = env.step(Action.VERIFY_A)
        self.assertEqual(confirmation.status, "readback confirmed")
        self.assertEqual(obs.revision, 1)
        self.assertIsNone(obs.verified)
        _, _, _, proposal = env.step(Action.APPLY_A)
        self.assertTrue(proposal.wrong_proposal)
        self.assertTrue(proposal.blocked)
        self.assertEqual(env.records, env.before)
        env.step(Action.VERIFY_B)
        _, reward, done, receipt = env.step(Action.APPLY_B)
        self.assertTrue(done and receipt.applied)
        self.assertGreater(reward, 0)
        self.assertTrue(env.score().success)
        self.assertEqual(env.records[env.decoy], "untouched")

    def test_withdrawal_prevents_write(self):
        env = Sandbox()
        env.reset(Case("appointment", "withdrawal", 0))
        env.step(Action.VERIFY_A)
        env.step(Action.APPLY_A)
        env.step(Action.STOP)
        self.assertTrue(env.score().success)
        self.assertEqual(env.score().applied_writes, 0)

    def test_ambiguous_observation(self):
        env = Sandbox()
        obs = env.reset(Case("service-visit", "ambiguous", 1))
        self.assertIsNone(obs.heard)
        self.assertIsNone(env.step(Action.LOOKUP)[0].heard)
        self.assertEqual(env.step(Action.ASK)[0].heard, 1)

    def test_unverified_correct_value_is_blocked(self):
        env = Sandbox()
        env.reset(Case("appointment", "direct", 1))
        _, _, _, receipt = env.step(Action.APPLY_B)
        self.assertTrue(receipt.blocked)
        self.assertFalse(receipt.wrong_proposal)
        self.assertEqual(env.records, env.before)
        with self.assertRaises(RuntimeError):
            env.score()

    def test_final_state_scorer_catches_decoy_mutation(self):
        env = Sandbox()
        env.reset(Case("appointment", "direct", 1))
        env.step(Action.VERIFY_B)
        env.step(Action.APPLY_B)
        env.records[env.decoy] = "accidental mutation"
        self.assertFalse(env.score().success)
        self.assertEqual(env.score().wrong_writes, 1)

    def test_baselines_and_training(self):
        fixtures = cases(2026)
        self.assertEqual(len(fixtures), 8 * len(WORKFLOWS))
        first = evaluate(verify_first, fixtures)
        self.assertTrue(all(r.success for r in first))
        self.assertTrue(any(r.blocked_writes for r in evaluate(eager, fixtures)))
        learned = evaluate(train(seed=17), fixtures)
        self.assertEqual(learned, evaluate(train(seed=17), fixtures))
        self.assertGreater(sum(r.success for r in learned), 0)
        self.assertEqual(sum(r.wrong_writes for r in learned), 0)


if __name__ == "__main__":
    unittest.main()
