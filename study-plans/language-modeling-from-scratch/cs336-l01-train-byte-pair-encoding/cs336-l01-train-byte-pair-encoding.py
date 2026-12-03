
def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    vocab = {}
    merges = []

    token_bytes = {i: bytes([i]) for i in range(256)}
    sequences = [list(s.encode("utf-8")) for s in corpus]

    next_id = 256

    while next_id < vocab_size:
        counts = {}

        for seq in sequences:
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                counts[pair] = counts.get(pair, 0) + 1

        if not counts:
            break

        best_pair = max(
            counts,
            key=lambda p: (
                counts[p],
                token_bytes[p[0]],
                token_bytes[p[1]],
                p[0],
                p[1]
            )
        )

        left, right = best_pair
        new_bytes = token_bytes[left] + token_bytes[right]

        vocab[next_id] = list(new_bytes)
        merges.append([left, right, next_id])

        token_bytes[next_id] = new_bytes

        for i in range(len(sequences)):
            seq = sequences[i]
            new_seq = []
            j = 0

            while j < len(seq):
                if (j + 1 < len(seq) and
                    seq[j] == left and seq[j + 1] == right):
                    new_seq.append(next_id)
                    j += 2
                else:
                    new_seq.append(seq[j])
                    j += 1

            sequences[i] = new_seq

        next_id += 1

    return {
        "vocab": [[k, v] for k, v in vocab.items()],
        "merges": merges
    }
