from env import GridWorld
from dataset import generate_dataset, biased_policy
from offline_rl import fitted_q_iteration
from active_sampling import estimate_state_distribution, rg_adc_action
from metrics import evaluate_policy


def run():
    env = GridWorld()

    print("=== Step 1: Generate Biased Offline Dataset ===")
    data, counts = generate_dataset(env, biased_policy, N=1000)

    print("Dataset size:", len(data))

    print("\n=== Step 2: Train Offline Policy ===")
    Q, pi = fitted_q_iteration(data)

    before = evaluate_policy(env, pi)
    print("Performance BEFORE:", round(before, 4))

    print("\n=== Step 3: Estimate State Distribution ===")
    d_est = estimate_state_distribution(env, pi)

    print("\n=== Step 4: Active Data Collection ===")
    new_data = []
    s = env.reset()

    steps = 1500

    for t in range(steps):
        a = rg_adc_action(env, Q, counts, d_est, s)
        ns, r, done = env.step(s, a)

        new_data.append((s, a, r, ns))
        counts[(s, a)] += 1

        if done:
            s = env.reset()
        else:
            s = ns

        if (t + 1) % 300 == 0:
            print(f"Collected {t+1}/{steps} samples")

    print("\n=== Step 5: Retrain ===")
    data += new_data
    Q_new, pi_new = fitted_q_iteration(data)

    after = evaluate_policy(env, pi_new)

    print("\n=== RESULTS ===")
    print("Before:", round(before, 4))
    print("After :", round(after, 4))
    print("Improvement:", round(after - before, 4))


if __name__ == "__main__":
    run()