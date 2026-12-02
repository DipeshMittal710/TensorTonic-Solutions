
import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    n = len(policy_logits)

    N = np.zeros(n, dtype=np.int64)
    W = np.zeros(n, dtype=np.float64)
    Q = np.zeros(n, dtype=np.float64)
    P = np.zeros(n, dtype=np.float64)

    legal = np.asarray(legal_mask, dtype=bool)

    if np.any(legal):
        m = np.max(policy_logits[legal])
        exp_values = np.exp(policy_logits[legal] - m)
        P[legal] = exp_values / np.sum(exp_values)

    return {
        "N": N,
        "W": W,
        "Q": Q,
        "P": P
    }
