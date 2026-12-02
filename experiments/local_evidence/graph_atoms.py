"""Predict RadGraph ER atoms from frozen BiomedCLIP image embeddings."""
from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from threadpoolctl import threadpool_limits


def er_atoms(graph):
    """Extract the sets used by RadGraph's official partial-reward scorer."""
    atoms = set()
    for entity in graph["entities"].values():
        atom = (entity["tokens"], entity["label"])
        atoms.add((*atom, True) if entity["relations"] else atom)
    return atoms


def _incidence(graphs, vocabulary):
    indices = []
    offsets = [0]
    sizes = []
    for graph in graphs:
        atoms = er_atoms(graph)
        sizes.append(len(atoms))
        indices.extend(sorted(vocabulary[a] for a in atoms if a in vocabulary))
        offsets.append(len(indices))
    matrix = sparse.csr_matrix(
        (np.ones(len(indices), dtype=np.float32), indices, offsets),
        shape=(len(sizes), len(vocabulary)),
    )
    return matrix, np.asarray(sizes, dtype=np.float32)


def _feature_matrix(views, feature):
    views = np.asarray(views, dtype=np.float32)
    if views.ndim != 3 or views.shape[1:] != (2, 512) or not np.isfinite(views).all():
        raise ValueError("Expected finite paired BiomedCLIP embeddings [n, 2, 512]")
    if feature == "concat":
        return views.reshape(len(views), -1)
    if feature == "mean":
        return views.mean(axis=1)
    if feature in ("frontal", "lateral"):
        return views[:, 0 if feature == "frontal" else 1, :]
    raise ValueError(f"Unknown image feature: {feature}")


@dataclass
class GraphAtomProbe:
    feature: str
    atom_index: dict
    feature_mean: np.ndarray
    coefficients: np.ndarray
    prior: np.ndarray
    mean_size: float
    upper_size: float
    shrinkage: float

    def predict(self, query_views):
        """Return atom probabilities in atom_index order and expected graph sizes."""
        centered = _feature_matrix(query_views, self.feature) - self.feature_mean
        with threadpool_limits(limits=2):
            estimates = centered @ self.coefficients
        atom_probabilities = np.clip(estimates[:, :-1] + self.prior, 0, 1)
        atom_probabilities = (1 - self.shrinkage) * atom_probabilities + self.shrinkage * self.prior
        graph_sizes = np.clip(estimates[:, -1] + self.mean_size, 0, self.upper_size)
        return atom_probabilities, graph_sizes

    def score(self, query_views, candidate_graphs, *, centered=False, rare_power=0.0):
        """Approximate expected ER F1, with optional frequency adjustment."""
        if not 0 <= rare_power <= 1:
            raise ValueError("rare_power must be between zero and one")
        probabilities, graph_sizes = self.predict(query_views)
        known_atoms, candidate_sizes = _incidence(candidate_graphs, self.atom_index)
        if centered:
            probabilities = probabilities - self.prior
        if rare_power:
            rarity = np.maximum(self.prior, 0.005) ** -rare_power
            rarity /= np.average(rarity, weights=self.prior)
            probabilities = probabilities * np.clip(rarity, 0.25, 5)
        intersections = (known_atoms @ probabilities.T).T
        sizes = graph_sizes[:, None] + candidate_sizes[None, :]
        return np.divide(2 * intersections, sizes, out=np.zeros_like(intersections), where=sizes > 0)


def fit_atoms(
    train_views, train_graphs, *, regularization=0.35, feature="concat", min_count=5, shrinkage=0.05,
):
    """Fit multi-output ridge on TRAIN report atoms and report graph size."""
    if regularization <= 0 or min_count < 1 or not 0 <= shrinkage <= 1:
        raise ValueError("Expected positive regularization and count, and shrinkage in [0, 1]")
    graphs = list(train_graphs)
    features = _feature_matrix(train_views, feature)
    if len(graphs) != len(features) or len(graphs) < 2:
        raise ValueError("TRAIN views and graphs must describe the same studies")
    counts = {}
    for graph in graphs:
        for atom in er_atoms(graph):
            counts[atom] = counts.get(atom, 0) + 1
    atom_index = {a: i for i, a in enumerate(sorted(a for a, n in counts.items() if n >= min_count))}
    if not atom_index:
        raise ValueError("No TRAIN graph atom reaches min_count")
    binary, sizes = _incidence(graphs, atom_index)
    matrix = np.column_stack((binary.toarray(), sizes))
    responses_mean = matrix.mean(axis=0)
    feature_mean = features.mean(axis=0)
    x = features - feature_mean

    with threadpool_limits(limits=2):
        gram = x.T @ x
        scaling = max(float(np.trace(gram) / len(gram)), 1e-8)
        gram.flat[:: len(gram) + 1] += regularization * scaling
        rhs = x.T @ (matrix - responses_mean)
        coefficients = linalg.solve(gram, rhs, assume_a="pos", check_finite=False)

    return GraphAtomProbe(
        feature=feature, atom_index=atom_index, feature_mean=feature_mean,
        coefficients=coefficients, prior=responses_mean[:-1], mean_size=float(responses_mean[-1]),
        upper_size=float(sizes.max()), shrinkage=shrinkage,
    )
