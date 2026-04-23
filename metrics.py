def evaluate_policy(env, policy, episodes=50):
    total_reward = 0

    for _ in range(episodes):
        s = env.reset()
        done = False
        episode_reward = 0

        while not done:
            a = policy(s)
            s, r, done = env.step(s, a)
            episode_reward += r

        total_reward += episode_reward

    return total_reward / episodes