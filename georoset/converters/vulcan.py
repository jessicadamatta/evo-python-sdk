"""
converters/vulcan.py — Convenções de rotação do Vulcan (Maptek).

Discos Estruturais
------------------
    - Parâmetro 1: Bearing (azimute da NORMAL ao plano, 0–360° CW from N)
    - Parâmetro 2: Plunge (ângulo da normal ACIMA do horizontal, 0–90°)
    DIFERENTE do dip direction — bearing é o azimute da normal, não do mergulho.

Variograma (Anisotropia)
------------------------
    Sequência de rotações: Bearing (X) → Plunge (Y) → Dip (Z)
    Fórmula: R = Rx(α) · Ry(β) · Rz(γ)

Modelo de Blocos
----------------
    Sequência de rotações: Bearing (X) → Plunge (Y) → Dip (Z)
    Fórmula: R = Rx(α) · Ry(β) · Rz(γ)
    (mesma sequência do variograma)

Sistema de coordenadas interno GeoRoset: X=Leste, Y=Norte, Z=Cima.
"""

import numpy as np
from core.rotations import rot_x, rot_y, rot_z, matrix_to_euler_xyz
from core.rotations import dip_dipdirection_to_normal, normal_to_dip_dipdirection


# ---------------------------------------------------------------------------
# Discos Estruturais — Vulcan usa bearing da NORMAL, não do mergulho
# ---------------------------------------------------------------------------

def vulcan_disc_to_normal(bearing: float, plunge: float) -> np.ndarray:
    """Converte disco estrutural Vulcan em vetor normal unitário.

    Converte primeiro para dip/dip_direction e depois para normal.

    Parâmetros
    ----------
    bearing : float
        Azimute da normal ao plano em graus [0, 360).
    plunge : float
        Ângulo da normal acima do horizontal em graus [0, 90].

    Retorna
    -------
    np.ndarray
        Vetor normal unitário no sistema X=Leste, Y=Norte, Z=Cima.
    """
    dip_direction = (bearing + 180.0) % 360.0
    dip = 90.0 - plunge
    return dip_dipdirection_to_normal(dip, dip_direction)


def normal_to_vulcan_disc(normal: np.ndarray) -> tuple[float, float]:
    """Converte vetor normal em disco estrutural Vulcan.

    Parâmetros
    ----------
    normal : np.ndarray, shape (3,)
        Vetor normal no sistema X=Leste, Y=Norte, Z=Cima.

    Retorna
    -------
    tuple[float, float]
        (bearing, plunge) em graus.
    """
    dip, dip_dir = normal_to_dip_dipdirection(normal)
    bearing = (dip_dir + 180.0) % 360.0
    plunge = 90.0 - dip
    return float(bearing), float(plunge)


def vulcan_to_leapfrog_disc(bearing: float, plunge: float) -> tuple[float, float]:
    """Converte disco estrutural de Vulcan para Leapfrog.

    Parâmetros
    ----------
    bearing : float
        Azimute da normal ao plano (Vulcan) [0, 360).
    plunge : float
        Ângulo da normal acima do horizontal (Vulcan) [0, 90].

    Retorna
    -------
    tuple[float, float]
        (dip_direction, dip) no formato Leapfrog.
    """
    dip_direction = (bearing + 180.0) % 360.0
    dip = 90.0 - plunge
    return float(dip_direction), float(dip)


def leapfrog_to_vulcan_disc(
    dip_direction: float, dip: float
) -> tuple[float, float]:
    """Converte disco estrutural de Leapfrog para Vulcan.

    Parâmetros
    ----------
    dip_direction : float
        Azimute da direção de mergulho (Leapfrog) [0, 360).
    dip : float
        Mergulho (Leapfrog) [0, 90].

    Retorna
    -------
    tuple[float, float]
        (bearing, plunge) no formato Vulcan.
    """
    bearing = (dip_direction + 180.0) % 360.0
    plunge = 90.0 - dip
    return float(bearing), float(plunge)


def vulcan_to_isatis_disc(bearing: float, plunge: float) -> tuple[float, float]:
    """Converte disco estrutural de Vulcan para Isatis.neo.

    Parâmetros
    ----------
    bearing : float
        Azimute da normal ao plano (Vulcan) [0, 360).
    plunge : float
        Ângulo da normal acima do horizontal (Vulcan) [0, 90].

    Retorna
    -------
    tuple[float, float]
        (azimute, dip) no formato Isatis.neo.
    """
    azimute = (bearing + 180.0) % 360.0
    dip = 90.0 - plunge
    return float(azimute), float(dip)


def isatis_to_vulcan_disc(azimute: float, dip: float) -> tuple[float, float]:
    """Converte disco estrutural de Isatis.neo para Vulcan.

    Parâmetros
    ----------
    azimute : float
        Azimute da dip direction (Isatis.neo) [0, 360).
    dip : float
        Mergulho (Isatis.neo) [0, 90].

    Retorna
    -------
    tuple[float, float]
        (bearing, plunge) no formato Vulcan.
    """
    bearing = (azimute + 180.0) % 360.0
    plunge = 90.0 - dip
    return float(bearing), float(plunge)


# ---------------------------------------------------------------------------
# Variograma — Sequência X-Y-Z: R = Rx(α) · Ry(β) · Rz(γ)
# ---------------------------------------------------------------------------

def vulcan_vario_to_matrix(
    bearing: float, plunge: float, dip: float
) -> np.ndarray:
    """Constrói a matriz de rotação da elipsoide de variograma do Vulcan.

    Sequência X-Y-Z:
        R = Rx(bearing) · Ry(plunge) · Rz(dip)

    Parâmetros
    ----------
    bearing : float
        Ângulo de bearing em graus.
    plunge : float
        Ângulo de plunge em graus.
    dip : float
        Ângulo de dip em graus.

    Retorna
    -------
    np.ndarray
        Matriz de rotação 3×3.
    """
    return rot_x(bearing) @ rot_y(plunge) @ rot_z(dip)


def matrix_to_vulcan_vario(R: np.ndarray) -> tuple[float, float, float]:
    """Decompõe matriz de rotação nos ângulos de variograma do Vulcan.

    Inverte a fórmula R = Rx(α) · Ry(β) · Rz(γ).

    Parâmetros
    ----------
    R : np.ndarray, shape (3, 3)
        Matriz de rotação da elipsoide.

    Retorna
    -------
    tuple[float, float, float]
        (bearing, plunge, dip) em graus.
    """
    alpha, beta, gamma = matrix_to_euler_xyz(R)
    return float(alpha), float(beta), float(gamma)


# ---------------------------------------------------------------------------
# Modelo de Blocos — Sequência X-Y-Z (mesma do variograma)
# ---------------------------------------------------------------------------

def vulcan_block_to_matrix(
    bearing: float, plunge: float, dip: float
) -> np.ndarray:
    """Constrói a matriz de rotação do modelo de blocos do Vulcan.

    Sequência X-Y-Z:
        R = Rx(bearing) · Ry(plunge) · Rz(dip)

    Parâmetros
    ----------
    bearing : float
        Ângulo de bearing em graus.
    plunge : float
        Ângulo de plunge em graus.
    dip : float
        Ângulo de dip em graus.

    Retorna
    -------
    np.ndarray
        Matriz de rotação 3×3.
    """
    return rot_x(bearing) @ rot_y(plunge) @ rot_z(dip)


def matrix_to_vulcan_block(R: np.ndarray) -> tuple[float, float, float]:
    """Decompõe matriz de rotação nos ângulos de modelo de blocos do Vulcan.

    Inverte a fórmula R = Rx(α) · Ry(β) · Rz(γ).

    Parâmetros
    ----------
    R : np.ndarray, shape (3, 3)
        Matriz de rotação.

    Retorna
    -------
    tuple[float, float, float]
        (bearing, plunge, dip) em graus.
    """
    alpha, beta, gamma = matrix_to_euler_xyz(R)
    return float(alpha), float(beta), float(gamma)


# ---------------------------------------------------------------------------
# Conversões cruzadas de variograma
# ---------------------------------------------------------------------------

def leapfrog_to_vulcan_vario(
    azimute_lf: float, plunge_lf: float, rake_lf: float
) -> tuple[float, float, float]:
    """Converte ângulos de variograma de Leapfrog para Vulcan.

    Parâmetros
    ----------
    azimute_lf, plunge_lf, rake_lf : float
        Ângulos no formato Leapfrog em graus.

    Retorna
    -------
    tuple[float, float, float]
        (bearing, plunge, dip) no formato Vulcan em graus.
    """
    from converters.leapfrog import leapfrog_vario_to_matrix
    R = leapfrog_vario_to_matrix(azimute_lf, plunge_lf, rake_lf)
    return matrix_to_vulcan_vario(R)


def vulcan_to_leapfrog_vario(
    bearing_v: float, plunge_v: float, dip_v: float
) -> tuple[float, float, float]:
    """Converte ângulos de variograma de Vulcan para Leapfrog.

    Parâmetros
    ----------
    bearing_v, plunge_v, dip_v : float
        Ângulos no formato Vulcan em graus.

    Retorna
    -------
    tuple[float, float, float]
        (azimute, plunge, rake) no formato Leapfrog em graus.
    """
    from converters.leapfrog import matrix_to_leapfrog_vario
    R = vulcan_vario_to_matrix(bearing_v, plunge_v, dip_v)
    return matrix_to_leapfrog_vario(R)


# ---------------------------------------------------------------------------
# Conversões cruzadas de modelo de blocos
# ---------------------------------------------------------------------------

def leapfrog_to_vulcan_block(
    bearing_lf: float, plunge_lf: float, dip_lf: float
) -> tuple[float, float, float]:
    """Converte ângulos de modelo de blocos de Leapfrog para Vulcan.

    Parâmetros
    ----------
    bearing_lf, plunge_lf, dip_lf : float
        Ângulos no formato Leapfrog em graus.

    Retorna
    -------
    tuple[float, float, float]
        (bearing, plunge, dip) no formato Vulcan em graus.
    """
    from converters.leapfrog import leapfrog_block_to_matrix
    R = leapfrog_block_to_matrix(bearing_lf, plunge_lf, dip_lf)
    return matrix_to_vulcan_block(R)


def vulcan_to_leapfrog_block(
    bearing_v: float, plunge_v: float, dip_v: float
) -> tuple[float, float, float]:
    """Converte ângulos de modelo de blocos de Vulcan para Leapfrog.

    Parâmetros
    ----------
    bearing_v, plunge_v, dip_v : float
        Ângulos no formato Vulcan em graus.

    Retorna
    -------
    tuple[float, float, float]
        (bearing, plunge, dip) no formato Leapfrog em graus.
    """
    from converters.leapfrog import matrix_to_leapfrog_block
    R = vulcan_block_to_matrix(bearing_v, plunge_v, dip_v)
    return matrix_to_leapfrog_block(R)
