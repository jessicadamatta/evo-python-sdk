"""
core/blockmodel.py — Utilitários para rotação de modelo de blocos.

A rotação de um modelo de blocos define a orientação dos eixos locais
(U, V, W) do grid de blocos em relação ao sistema de coordenadas global.

Sistema de coordenadas interno: X=Leste, Y=Norte, Z=Cima (dextrogiro).
"""

import numpy as np


def block_axes(rotation_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrai os vetores dos eixos locais (U, V, W) da matriz de rotação.

    Parâmetros
    ----------
    rotation_matrix : np.ndarray, shape (3, 3)
        Matriz de rotação do modelo de blocos.
        Coluna 0 = eixo U (vermelho), coluna 1 = eixo V (verde),
        coluna 2 = eixo W (azul).

    Retorna
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (u_vec, v_vec, w_vec) — vetores unitários dos eixos locais
        no sistema de coordenadas global.
    """
    R = np.asarray(rotation_matrix, dtype=float)
    return R[:, 0], R[:, 1], R[:, 2]


def unit_box_corners(rotation_matrix: np.ndarray) -> np.ndarray:
    """Gera os 8 vértices de um cubo unitário rotacionado.

    Útil para visualização da orientação do modelo de blocos.

    Parâmetros
    ----------
    rotation_matrix : np.ndarray, shape (3, 3)
        Matriz de rotação do modelo de blocos.

    Retorna
    -------
    np.ndarray, shape (8, 3)
        Coordenadas dos 8 vértices do cubo no sistema global.
    """
    R = np.asarray(rotation_matrix, dtype=float)
    # Vértices do cubo unitário centrado na origem, no sistema local
    corners_local = np.array([
        [s1 * 0.5, s2 * 0.5, s3 * 0.5]
        for s1 in [-1, 1]
        for s2 in [-1, 1]
        for s3 in [-1, 1]
    ])  # shape (8, 3)
    return (R @ corners_local.T).T  # shape (8, 3)
