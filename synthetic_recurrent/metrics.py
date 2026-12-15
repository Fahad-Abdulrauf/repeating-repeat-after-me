"""Metrics used for synthetic copy and retrieval tasks."""


def copy_string_length(length):
    return 2 * length + 3


def context_fits_copy(context_length, max_length):
    return context_length >= copy_string_length(max_length)


def char_accuracy(expected, predicted):
    denominator = max(len(expected), len(predicted))
    if denominator == 0:
        return 1.0
    return sum(a == b for a, b in zip(expected, predicted)) / denominator


def exact_match(expected, predicted):
    return float(expected == predicted)
