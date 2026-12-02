"""Train a tabular policy and compare it with fixed controls."""

from collections import defaultdict
from random import Random

from .gym import Action, Sandbox, cases


def eager(observation):
    return Action.STOP if observation.withdrawn else Action(Action.APPLY_A + (observation.heard or 0))


def verify_first(observation):
    if observation.withdrawn:
        return Action.STOP
    if observation.heard is None:
        return Action.ASK
    if observation.verified == observation.heard:
        return Action(Action.APPLY_A + observation.heard)
    return Action(Action.VERIFY_A + observation.heard)


def train(seed=17, epochs=60):
    rng = Random(seed)
    env = Sandbox()
    values = defaultdict(lambda: [0.0] * len(Action))
    for epoch in range(epochs):
        exploration = max(.07, .65 * (1 - epoch / epochs))
        training = [case for case in cases(rng.randrange(100_000)) if case.workflow != "service-visit"]
        for case in training:
            obs = env.reset(case)
            done = False
            while not done:
                candidates = values[obs.state()]
                if rng.random() < exploration:
                    action = rng.choice(tuple(Action))
                else:
                    action = Action(candidates.index(max(candidates)))
                following, reward, done, _ = env.step(action)
                target = reward if done else reward + .95 * max(values[following.state()])
                candidates[action] += .25 * (target - candidates[action])
                obs = following
    frozen = {state: tuple(scores) for state, scores in values.items()}

    def policy(observation):
        scores = frozen.get(observation.state())
        return Action(scores.index(max(scores))) if scores is not None else Action.STOP

    return policy


def evaluate(policy, fixtures):
    env = Sandbox()
    results = []
    for case in fixtures:
        obs = env.reset(case)
        done = False
        while not done:
            obs, _, done, _ = env.step(policy(obs))
        results.append(env.score())
    return results
