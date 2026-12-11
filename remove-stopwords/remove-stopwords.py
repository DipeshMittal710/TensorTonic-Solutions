def remove_stopwords(tokens: list, stopwords: list) -> list:
    stop_set = set(stopwords)

    result = []

    for word in tokens:
        if word not in stop_set:
            result.append(word)

    return result