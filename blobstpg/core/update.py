import numpy as np


def relationRenforcement(
    Conductivity: np.array,
    Flow: np.array,
    step: int,
    alpha: float,
    mu: float,
    delta: float,
    mode: str,
    activate_delta: bool,
) -> np.array:
    if mode == 'simple':
        if activate_delta:
            return np.maximum(0.0, (alpha * np.abs(Flow) - (mu - 1) * Conductivity) * (1 + delta))
        else:
            return np.maximum(0.0, alpha * np.abs(Flow) - (mu - 1) * Conductivity)
    if mode == 'vieillesse':
        loss = 1 * (1 - np.exp(-(step - 10) / 100)) if step > 10 else 0.5
        if activate_delta:
            return np.maximum(0.0, (alpha * np.abs(Flow) - (loss - 1) * Conductivity) * (1 + delta))
        else:
            return np.maximum(0.0, alpha * np.abs(Flow) - (loss - 1) * Conductivity)
    return Conductivity


def miseAJourDébits(
    Graphe: np.array,
    Best_blob: np.array,
    Blob: np.array,
    step: int,
    Pressions: np.array,
    alpha: float,
    mu: float,
    delta: float,
    evol: bool,
    mode: str,
    arbreDeSteiner: np.array,
) -> None:
    n = np.shape(Graphe)[0]
    valid_edge_mask = Blob != np.inf

    Q_matrix = np.full_like(Blob, 0.0, dtype=float)
    P_diff = Pressions[:, np.newaxis] - Pressions[np.newaxis, :]
    Q_matrix[valid_edge_mask] = Blob[valid_edge_mask] * P_diff[valid_edge_mask] / Graphe[valid_edge_mask]

    best_blob_mask = valid_edge_mask & (Best_blob != np.inf)

    if np.any(valid_edge_mask):
        Blob[valid_edge_mask] = relationRenforcement(
            Blob[valid_edge_mask], Q_matrix[valid_edge_mask], step, alpha, mu, delta, mode, False
        )

    if evol:
        Blob[best_blob_mask] = relationRenforcement(
            Blob[best_blob_mask], Q_matrix[best_blob_mask], step, alpha, mu, delta, mode, True
        )


def miseAjourRayons(Blob: np.array, epsilon: float) -> None:
    Blob[Blob < epsilon] = np.inf


def miseAJour(
    Graphe: np.array,
    Best_blob: np.array,
    Blob: np.array,
    step: int,
    Pression: np.array,
    alpha: float,
    mu: float,
    delta: float,
    epsilon: float,
    evol: bool,
    mode: str = 'simple',
    arbreDeSteiner: np.array = ([],),
) -> None:
    miseAJourDébits(Graphe, Best_blob, Blob, step, Pression, alpha, mu, delta, evol, mode, arbreDeSteiner)
    miseAjourRayons(Blob, epsilon)
