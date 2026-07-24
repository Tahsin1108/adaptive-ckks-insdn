from __future__ import annotations

import numpy as np


def _tenseal():
    import tenseal as ts
    return ts


def encrypted_linear_single(context, x, weights, bias):
    ts = _tenseal()
    encrypted = ts.ckks_vector(
        context, np.asarray(x, dtype=np.float64).tolist()
    )
    result = encrypted.dot(
        np.asarray(weights, dtype=np.float64).tolist()
    )
    result += float(bias)
    return encrypted, result


def build_linear_batch_matrix(weights, batch_size: int):
    weights = np.asarray(weights, dtype=np.float64)
    feature_count = len(weights)
    matrix = np.zeros(
        (batch_size * feature_count, batch_size),
        dtype=np.float64,
    )
    for batch_index in range(batch_size):
        start = batch_index * feature_count
        matrix[
            start : start + feature_count, batch_index
        ] = weights
    return matrix


def encrypted_linear_batch(
    context,
    X,
    weights,
    bias,
    matrix=None,
):
    ts = _tenseal()
    X = np.asarray(X, dtype=np.float64)
    batch_size, feature_count = X.shape
    if matrix is None:
        matrix = build_linear_batch_matrix(weights, batch_size)
    encrypted = ts.ckks_vector(context, X.reshape(-1).tolist())
    result = encrypted.matmul(matrix.tolist())
    result += [float(bias)] * batch_size
    return encrypted, result


def encrypted_square_single(
    context,
    x,
    fc1_weight,
    fc1_bias,
    fc2_weight,
    fc2_bias,
):
    ts = _tenseal()
    encrypted = ts.ckks_vector(
        context, np.asarray(x, dtype=np.float64).tolist()
    )
    hidden = encrypted.matmul(
        np.asarray(fc1_weight, dtype=np.float64).T.tolist()
    )
    hidden += np.asarray(fc1_bias, dtype=np.float64).tolist()
    hidden = hidden.square()
    output = hidden.matmul(
        np.asarray(fc2_weight, dtype=np.float64).T.tolist()
    )
    output += np.asarray(fc2_bias, dtype=np.float64).tolist()
    return encrypted, output


def build_square_batch_matrices(
    fc1_weight,
    fc2_weight,
    batch_size: int,
):
    fc1_weight = np.asarray(fc1_weight, dtype=np.float64)
    fc2_weight = np.asarray(fc2_weight, dtype=np.float64)
    hidden_count, feature_count = fc1_weight.shape

    first = np.zeros(
        (
            batch_size * feature_count,
            batch_size * hidden_count,
        ),
        dtype=np.float64,
    )
    second = np.zeros(
        (batch_size * hidden_count, batch_size),
        dtype=np.float64,
    )
    for batch_index in range(batch_size):
        in_start = batch_index * feature_count
        hidden_start = batch_index * hidden_count
        first[
            in_start : in_start + feature_count,
            hidden_start : hidden_start + hidden_count,
        ] = fc1_weight.T
        second[
            hidden_start : hidden_start + hidden_count,
            batch_index,
        ] = fc2_weight.reshape(-1)
    return first, second


def encrypted_square_batch(
    context,
    X,
    fc1_weight,
    fc1_bias,
    fc2_weight,
    fc2_bias,
    matrices=None,
):
    X = np.asarray(X, dtype=np.float64)
    batch_size = len(X)
    hidden_count = len(fc1_bias)
    if matrices is None:
        matrices = build_square_batch_matrices(
            fc1_weight, fc2_weight, batch_size
        )
    first, second = matrices

    ts = _tenseal()
    encrypted = ts.ckks_vector(context, X.reshape(-1).tolist())
    hidden = encrypted.matmul(first.tolist())
    hidden += np.tile(
        np.asarray(fc1_bias, dtype=np.float64), batch_size
    ).tolist()
    hidden = hidden.square()
    output = hidden.matmul(second.tolist())
    output += [float(np.asarray(fc2_bias).reshape(-1)[0])] * batch_size
    return encrypted, output
