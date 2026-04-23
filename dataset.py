import random
from collections import defaultdict

# 🔴 biased policy (important!)
def biased_policy(state):
    if random.random() < 0.7:
        return 2  # left
    else:
        return random.choice([0,1,3])


def generate_dataset(env, policy, N=1000):  # 🔴 reduced dataset size
    data = []
    counts = defaultdict(int)

    state = env.reset()

    for _ in range(N):
        action = policy(state)
        next_state, reward, done = env.step(state, action)

        data.append((state, action, reward, next_state))
        counts[(state, action)] += 1

        if done:
            state = env.reset()
        else:
            state = next_state

    return data, counts