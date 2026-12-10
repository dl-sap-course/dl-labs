"""Small problems on which the choices of an optimiser can be seen."""
import math

import torch


def underdetermined_regression(equations: int = 20, unknowns: int = 100, used: int = 5, seed: int = 0, with_truth: bool = False):
    """Fewer equations than unknowns: infinitely many weight vectors fit the training data exactly.

    The true answer uses only ``used`` of the unknowns. Returns training data (A, b), test data
    (A_test, b_test) and the smallest weight vector that fits the training data; with ``with_truth``, also the weights
    of the rule that made the targets.
    """
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(equations, unknowns, generator=g)
    truth = torch.zeros(unknowns)
    truth[:used] = torch.randn(used, generator=g)
    A_test = torch.randn(1000, unknowns, generator=g)
    smallest = torch.linalg.pinv(A) @ (A @ truth)            # the pseudo-inverse gives the solution of smallest norm
    if with_truth:
        return A, A @ truth, A_test, A_test @ truth, smallest, truth
    return A, A @ truth, A_test, A_test @ truth, smallest


def valley(curvatures=(25.0, 1.0)):
    """f(x, y) = (c1 x^2 + c2 y^2) / 2: a narrow valley, steep across and shallow along."""
    c = torch.tensor(curvatures)
    return lambda w: 0.5 * (c * w ** 2).sum(dim=-1)


def random_features_regression(n_train: int = 100, dim: int = 20, noise: float = 0.3, seed: int = 0):
    """Noisy linear data, to be fitted with random ReLU features. Returns X, y, X_test, y_test.

    The test points, the true weights and the first 100 training points do not depend on n_train:
    a run with more points adds points to the same problem."""
    g = torch.Generator().manual_seed(seed)
    first = 100
    X, X_test = torch.randn(first, dim, generator=g), torch.randn(2000, dim, generator=g)
    truth = torch.randn(dim, generator=g) / math.sqrt(dim)
    e = torch.randn(first, generator=g)                                     # unit noise of each training point
    if n_train > first:
        X, e = torch.cat([X, torch.randn(n_train - first, dim, generator=g)]), torch.cat([e, torch.randn(n_train - first, generator=g)])
    X, e = X[:n_train], e[:n_train]
    return X, X @ truth + noise * e, X_test, X_test @ truth


def two_tasks(n: int = 2000, dim: int = 10, seed: int = 0):
    """Inputs and two unrelated targets computed from them."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, dim, generator=g)
    a, b = torch.randn(dim, generator=g), torch.randn(dim, generator=g)
    return X, torch.sin(X @ a), torch.cos(1.5 * X @ b)


def modular_addition(p: int = 53, train_share: float = 0.5, seed: int = 0):
    """All pairs (a, b) with a, b < p, labelled (a + b) mod p, split at random into training and test pairs."""
    pairs = torch.cartesian_prod(torch.arange(p), torch.arange(p))
    labels = (pairs[:, 0] + pairs[:, 1]) % p
    order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed))
    cut = int(train_share * len(pairs))
    return pairs[order[:cut]], labels[order[:cut]], pairs[order[cut:]], labels[order[cut:]]
