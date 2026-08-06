"""Returns a fixed value. The candidate is irrelevant to what sleep_probe
measures -- the shard controls the duration -- so this exists only to give
the evaluator something to call."""


def run():
    return 1.0
