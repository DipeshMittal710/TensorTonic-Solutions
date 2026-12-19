
import numpy as np

def mc_policy_evaluation(episodes: list, gamma: float, n_states: int) -> np.ndarray:
    returns_sum = np.zeros(n_states)
    returns_count = np.zeros(n_states)

    for episode in episodes:
        visited = set()

        for t in range(len(episode)):
            state, reward = episode[t]

            if state not in visited:
                visited.add(state)

                G = 0
                discount = 1

                for j in range(t, len(episode)):
                    G += discount * episode[j][1]
                    discount *= gamma

                returns_sum[state] += G
                returns_count[state] += 1

    values = np.zeros(n_states)

    for s in range(n_states):
        if returns_count[s] > 0:
            values[s] = returns_sum[s] / returns_count[s]

    return values
