import numpy as np
import random

def compute_bonus(counts, s, a):
    return 1.0 / np.sqrt(counts[(s,a)] + 1)


def estimate_state_distribution(env, policy, episodes=50):
    dist = {}
    for s in env.get_all_states():
        dist[s] = 0

    for _ in range(episodes):
        s = env.reset()
        done = False
        while not done:
            dist[s] += 1
            a = policy(s)
            s, _, done = env.step(s, a)

    total = sum(dist.values())
    for s in dist:
        dist[s] /= total

    return dist


def rg_adc_action(env, Q, counts, d_est, state):
    actions = env.get_actions()

    scores = []
    for a in actions:
        bonus = compute_bonus(counts, state, a)
        score = d_est[state] * bonus
        scores.append(score)

    return actions[np.argmax(scores)]