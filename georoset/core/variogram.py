"""
core/variogram.py — Utilitários para parâmetros de variograma (anisotropia).

A elipsoide de anisotropia é definida por três alcances (a1, a2, a3) e
por uma matriz de rotação que orienta os eixos da elipsoide no espaço.

Sistema de coordenadas interno: X=Leste, Y=Norte, Z=Cima (dextrogiro).
"""

import numpy as np


def ellipsoid_axes(
    rotation_matrix: np.ndarray,
    a1: float,
    a2: float,
    a3: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna os vetores dos eixos da elipsoide de anisotropia.

    Parâmetros
    ----------
    rotation_matrix : np.ndarray, shape (3, 3)
        Matriz de rotação que orienta os eixos da elipsoide.
        As colunas representam os eixos locais (u, v, w) no sistema global.
    a1 : float
        Maior alcance (máxima continuidade espacial).
    a2 : float
        Alcance intermediário.
    a3 : float
        Menor alcance (mínima continuidade, geralmente vertical).

    Retorna
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Três vetores (eixo1, eixo2, eixo3) com magnitude igual ao alcance
        correspondente, orientados no espaço pela matriz de rotação.
    """
    R = np.asarray(rotation_matrix, dtype=float)
    axis1 = a1 * R[:, 0]
    axis2 = a2 * R[:, 1]
    axis3 = a3 * R[:, 2]
    return axis1, axis2, axis3


def ellipsoid_surface_points(
    rotation_matrix: np.ndarray,
    a1: float,
    a2: float,
    a3: float,
    n_theta: int = 30,
    n_phi: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gera pontos na superfície da elipsoide de anisotropia para visualização.

    Parâmetros
    ----------
    rotation_matrix : np.ndarray, shape (3, 3)
        Matriz de rotação da elipsoide.
    a1, a2, a3 : float
        Alcances (semi-eixos) da elipsoide.
    n_theta, n_phi : int
        Resolução da malha esférica.

    Retorna
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Arrays X, Y, Z dos pontos na superfície (sistemas globais).
    """
    theta = np.linspace(0, np.pi, n_theta)
    phi = np.linspace(0, 2 * np.pi, n_phi)
    theta, phi = np.meshgrid(theta, phi)

    # Coordenadas no sistema local da elipsoide
    u = a1 * np.sin(theta) * np.cos(phi)
    v = a2 * np.sin(theta) * np.sin(phi)
    w = a3 * np.cos(theta)

    R = np.asarray(rotation_matrix, dtype=float)
    # Transforma para o sistema global
    shape = u.shape
    local = np.stack([u.ravel(), v.ravel(), w.ravel()])  # (3, N)
    global_ = R @ local  # (3, N)

    X = global_[0].reshape(shape)
    Y = global_[1].reshape(shape)
    Z = global_[2].reshape(shape)
    return X, Y, Z
