
def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    top_k = recommended[:k]

    relevant_count = sum(1 for item in top_k if item in relevant)

    precision = relevant_count / k if k > 0 else 0.0

    recall = relevant_count / len(relevant) if len(relevant) > 0 else 0.0

    return [precision, recall]
