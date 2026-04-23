from collections import defaultdict

def fitted_q_iteration(dataset, gamma=0.99, iterations=5):  # 🔴 reduced iterations
    Q = defaultdict(float)

    for _ in range(iterations):
        for (s, a, r, ns) in dataset:
            max_next = max(Q[(ns, a2)] for a2 in [0,1,2,3])
            Q[(s, a)] = r + gamma * max_next

    def policy(s):
        return max([0,1,2,3], key=lambda a: Q[(s,a)])

    return Q, policy