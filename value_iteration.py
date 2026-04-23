import numpy as np

def value_iteration(env, gamma=0.99, theta=1e-5):
    states = env.get_all_states()
    actions = env.get_actions()

    V = {s: 0 for s in states}

    while True:
        delta = 0
        for s in states:
            v = V[s]
            q_values = []

            for a in actions:
                ns, r, done = env.step(s, a)
                q = r + gamma * V[ns] * (not done)
                q_values.append(q)

            V[s] = max(q_values)
            delta = max(delta, abs(v - V[s]))

        if delta < theta:
            break

    # derive policy
    pi = {}
    for s in states:
        q_values = []
        for a in actions:
            ns, r, done = env.step(s, a)
            q = r + gamma * V[ns] * (not done)
            q_values.append(q)
        pi[s] = np.argmax(q_values)

    return V, pi