"""
converters/leapfrog.py — Convenções de rotação do Leapfrog Geo.

Discos Estruturais
------------------
    - Parâmetro 1: Dip Direction (azimute do mergulho, 0–360° CW from N)
    - Parâmetro 2: Dip (0–90°, abaixo do horizontal)
    Idêntico à convenção geológica padrão RHR.

Variograma (Anisotropia)
------------------------
    Sequência de rotações: Azimute (Z) → Plunge (X) → Rake (Z)
    Fórmula: R = Rz(−α) · Rx(−β) · Rz(γ)

Modelo de Blocos
----------------
    Sequência de rotações: Bearing (Z) → Plunge (X) → Dip (Z)
    Fórmula: R = Rz(α) · Rx(β) · Rz(γ)

Sistema de coordenadas interno GeoRoset: X=Leste, Y=Norte, Z=Cima.
"""

import numpy as np
from core.rotations import rot_x, rot_z, matrix_to_euler_zxz, matrix_to_euler_xyz
from core.rotations import dip_dipdirection_to_normal, normal_to_dip_dipdirection


# ---------------------------------------------------------------------------
# Discos Estruturais — funções de conversão com outros softwares
# ---------------------------------------------------------------------------

def leapfrog_disc_to_normal(dip_direction: float, dip: float) -> np.ndarray:
    """Converte disco estrutural Leapfrog em vetor normal unitário.

    Parâmetros
    ----------
    dip_direction : float
        Azimute da direção de mergulho em graus [0, 360).
    dip : float
        Mergulho em graus [0, 90].

    Retorna
    -------
    np.ndarray
        Vetor normal unitário no sistema X=Leste, Y=Norte, Z=Cima.
    """
    return dip_dipdirection_to_normal(dip, dip_direction)


def normal_to_leapfrog_disc(normal: np.ndarray) -> tuple[float, float]:
    """Converte vetor normal unitário em disco estrutural Leapfrog.

    Parâmetros
    ----------
    normal : np.ndarray, shape (3,)
        Vetor normal no sistema X=Leste, Y=Norte, Z=Cima.

    Retorna
    -------
    tuple[float, float]
        (dip_direction, dip) em graus.
    """
    dip, dip_dir = normal_to_dip_dipdirection(normal)
    return float(dip_dir), float(dip)


def leapfrog_to_vulcan_disc(
    dip_direction: float, dip: float
) -> tuple[float, float]:
    """Converte disco estrutural de Leapfrog para Vulcan.

    Leapfrog: (dip_direction, dip)
    Vulcan:   (bearing, plunge) onde bearing é o azimute da normal
              e plunge é o ângulo da normal acima do horizontal.

    Parâmetros
    ----------
    dip_direction : float
        Azimute da direção de mergulho [0, 360).
    dip : float
        Mergulho [0, 90].

    Retorna
    -------
    tuple[float, float]
        (bearing_vulcan, plunge_vulcan) em graus.
    """
    bearing = (dip_direction + 180.0) % 360.0
    plunge = 90.0 - dip
    return float(bearing), float(plunge)


def vulcan_to_leapfrog_disc(bearing: float, plunge: float) -> tuple[float, float]:
    """Converte disco estrutural de Vulcan para Leapfrog.

    Vulcan:   (bearing, plunge) — bearing da normal ao plano
    Leapfrog: (dip_direction, dip)

    Parâmetros
    ----------
    bearing : float
        Azimute da normal ao plano em graus [0, 360).
    plunge : float
        Ângulo da normal acima do horizontal em graus [0, 90].

    Retorna
    -------
    tuple[float, float]
        (dip_direction, dip) em graus.
    """
    dip_direction = (bearing + 180.0) % 360.0
    dip = 90.0 - plunge
    return float(dip_direction), float(dip)


def leapfrog_to_isatis_disc(
    dip_direction: float, dip: float
) -> tuple[float, float]:
    """Converte disco estrutural de Leapfrog para Isatis.neo.

    Isatis.neo usa a mesma convenção que o Leapfrog:
    azimute da dip direction + dip.

    Parâmetros
    ----------
    dip_direction : float
        Azimute da direção de mergulho [0, 360).
    dip : float
        Mergulho [0, 90].

    Retorna
    -------
    tuple[float, float]
        (azimute_isatis, dip_isatis) em graus.
    """
    return float(dip_direction), float(dip)


def isatis_to_leapfrog_disc(azimute: float, dip: float) -> tuple[float, float]:
    """Converte disco estrutural de Isatis.neo para Leapfrog.

    Convenção idêntica — apenas renomeia os parâmetros.

    Parâmetros
    ----------
    azimute : float
        Azimute da dip direction no Isatis.neo [0, 360).
    dip : float
        Mergulho [0, 90].

    Retorna
    -------
    tuple[float, float]
        (dip_direction, dip) em graus.
    """
    return float(azimute), float(dip)


# ---------------------------------------------------------------------------
# Variograma — matriz de rotação e conversões
# ---------------------------------------------------------------------------

def leapfrog_vario_to_matrix(
    azimute: float, plunge: float, rake: float
) -> np.ndarray:
    """Constrói a matriz de rotação da elipsoide de variograma do Leapfrog.

    Sequência Z-X-Z (com sinais específicos do Leapfrog):
        R = Rz(−azimute) · Rx(−plunge) · Rz(rake)

    Parâmetros
    ----------
    azimute : float
        Ângulo de azimute (bearing) em graus.
    plunge : float
        Ângulo de mergulho (plunge) em graus.
    rake : float
        Ângulo de rake em graus.

    Retorna
    -------
    np.ndarray
        Matriz de rotação 3×3.
    """
    return rot_z(-azimute) @ rot_x(-plunge) @ rot_z(rake)


def matrix_to_leapfrog_vario(R: np.ndarray) -> tuple[float, float, float]:
    """Decompõe matriz de rotação nos ângulos de variograma do Leapfrog.

    Inverte a fórmula R = Rz(−α) · Rx(−β) · Rz(γ) para obter (α, β, γ).

    Parâmetros
    ----------
    R : np.ndarray, shape (3, 3)
        Matriz de rotação da elipsoide.

    Retorna
    -------
    tuple[float, float, float]
        (azimute, plunge, rake) em graus.
    """
    # R = Rz(-a) Rx(-b) Rz(c) = Rz(-a) Rx(-b) Rz(c)
    # Equivalente a ZXZ com alpha'=-a, beta'=-b, gamma'=c
    # Extraímos alpha', beta', gamma' e invertemos os sinais de alpha e beta.
    alpha_neg, beta_neg, gamma = matrix_to_euler_zxz(R)
    azimute = (-alpha_neg) % 360.0
    plunge = (-beta_neg) % 360.0
    rake = gamma
    return float(azimute), float(plunge), float(rake)


# ---------------------------------------------------------------------------
# Modelo de blocos — matriz de rotação e conversões
# ---------------------------------------------------------------------------

def leapfrog_block_to_matrix(
    bearing: float, plunge: float, dip: float
) -> np.ndarray:
    """Constrói a matriz de rotação do modelo de blocos do Leapfrog.

    Sequência Z-X-Z:
        R = Rz(bearing) · Rx(plunge) · Rz(dip)

    Parâmetros
    ----------
    bearing : float
        Azimute (bearing) em graus.
    plunge : float
        Mergulho (plunge) em graus.
    dip : float
        Dip em graus.

    Retorna
    -------
    np.ndarray
        Matriz de rotação 3×3.
    """
    return rot_z(bearing) @ rot_x(plunge) @ rot_z(dip)


def matrix_to_leapfrog_block(R: np.ndarray) -> tuple[float, float, float]:
    """Decompõe matriz de rotação nos ângulos de modelo de blocos do Leapfrog.

    Inverte a fórmula R = Rz(α) · Rx(β) · Rz(γ) para obter (α, β, γ).

    Parâmetros
    ----------
    R : np.ndarray, shape (3, 3)
        Matriz de rotação.

    Retorna
    -------
    tuple[float, float, float]
        (bearing, plunge, dip) em graus.
    """
    alpha, beta, gamma = matrix_to_euler_zxz(R)
    return float(alpha), float(beta), float(gamma)
