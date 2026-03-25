"""
converters/isatis_neo.py — Convenções de rotação do Isatis.neo.

Discos Estruturais
------------------
    - Parâmetro 1: Azimute (0–360° CW from N) — idêntico ao Leapfrog
    - Parâmetro 2: Dip (0–90°)
    Convenção idêntica ao Leapfrog para discos estruturais.

Variograma (Anisotropia)
------------------------
    Sequência de rotações: Azimute (Z) → Mergulho (X) → Rake (X)
    Fórmula: R = Rz(−α) · Rx(−β) · Rx(ω)

    ATENÇÃO: O sinal do ângulo de mergulho β está sujeito a confirmação.
    A flag abaixo controla o sinal usado nas conversões.

Modelo de Blocos
----------------
    Sequência Z-X-Z — mesma ordem do Leapfrog, possivelmente sinais diferentes.
    # TODO: validar com documentação oficial Isatis.neo

Sistema de coordenadas interno GeoRoset: X=Leste, Y=Norte, Z=Cima.
"""

import numpy as np
from core.rotations import rot_x, rot_z, matrix_to_euler_zxz
from core.rotations import dip_dipdirection_to_normal, normal_to_dip_dipdirection

# Flag de sinal para o ângulo de mergulho do variograma.
# TODO: validar com documentação oficial Isatis.neo
ISATIS_NEO_SIGN_CONVENTION = -1  # -1 = sinal negativo (convenção atual assumida)


# ---------------------------------------------------------------------------
# Discos Estruturais
# ---------------------------------------------------------------------------

def isatis_disc_to_normal(azimute: float, dip: float) -> np.ndarray:
    """Converte disco estrutural Isatis.neo em vetor normal unitário.

    Parâmetros
    ----------
    azimute : float
        Azimute da direção de mergulho em graus [0, 360).
    dip : float
        Mergulho em graus [0, 90].

    Retorna
    -------
    np.ndarray
        Vetor normal unitário no sistema X=Leste, Y=Norte, Z=Cima.
    """
    return dip_dipdirection_to_normal(dip, azimute)


def normal_to_isatis_disc(normal: np.ndarray) -> tuple[float, float]:
    """Converte vetor normal em disco estrutural Isatis.neo.

    Parâmetros
    ----------
    normal : np.ndarray, shape (3,)
        Vetor normal no sistema X=Leste, Y=Norte, Z=Cima.

    Retorna
    -------
    tuple[float, float]
        (azimute, dip) em graus.
    """
    dip, dip_dir = normal_to_dip_dipdirection(normal)
    return float(dip_dir), float(dip)


def isatis_to_leapfrog_disc(azimute: float, dip: float) -> tuple[float, float]:
    """Converte disco estrutural de Isatis.neo para Leapfrog.

    Convenções idênticas — retorna os mesmos valores.

    Parâmetros
    ----------
    azimute : float
        Azimute da dip direction no Isatis.neo [0, 360).
    dip : float
        Mergulho [0, 90].

    Retorna
    -------
    tuple[float, float]
        (dip_direction, dip) no formato Leapfrog.
    """
    return float(azimute), float(dip)


def leapfrog_to_isatis_disc(
    dip_direction: float, dip: float
) -> tuple[float, float]:
    """Converte disco estrutural de Leapfrog para Isatis.neo.

    Parâmetros
    ----------
    dip_direction : float
        Azimute da direção de mergulho [0, 360).
    dip : float
        Mergulho [0, 90].

    Retorna
    -------
    tuple[float, float]
        (azimute, dip) no formato Isatis.neo.
    """
    return float(dip_direction), float(dip)


def isatis_to_vulcan_disc(azimute: float, dip: float) -> tuple[float, float]:
    """Converte disco estrutural de Isatis.neo para Vulcan.

    Parâmetros
    ----------
    azimute : float
        Azimute da dip direction [0, 360).
    dip : float
        Mergulho [0, 90].

    Retorna
    -------
    tuple[float, float]
        (bearing_vulcan, plunge_vulcan) em graus.
    """
    bearing = (azimute + 180.0) % 360.0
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


# ---------------------------------------------------------------------------
# Variograma
# ---------------------------------------------------------------------------

def isatis_vario_to_matrix(
    azimute: float, mergulho: float, rake: float
) -> np.ndarray:
    """Constrói a matriz de rotação da elipsoide de variograma do Isatis.neo.

    Sequência Z-X-X (com sinal controlado por ISATIS_NEO_SIGN_CONVENTION):
        R = Rz(−α) · Rx(SIGN · (−β)) · Rx(ω)

    ⚠️ Sinal do ângulo de mergulho a confirmar com documentação oficial.

    Parâmetros
    ----------
    azimute : float
        Ângulo de azimute em graus.
    mergulho : float
        Ângulo de mergulho em graus.
    rake : float
        Ângulo de rake em graus.

    Retorna
    -------
    np.ndarray
        Matriz de rotação 3×3.
    """
    # TODO: validar sinal do mergulho com documentação oficial Isatis.neo
    sign = ISATIS_NEO_SIGN_CONVENTION
    return rot_z(-azimute) @ rot_x(sign * mergulho) @ rot_x(rake)


def matrix_to_isatis_vario(R: np.ndarray) -> tuple[float, float, float]:
    """Decompõe matriz de rotação nos ângulos de variograma do Isatis.neo.

    Inverte R = Rz(−α) · Rx(sign·β) · Rx(ω).

    Parâmetros
    ----------
    R : np.ndarray, shape (3, 3)
        Matriz de rotação da elipsoide.

    Retorna
    -------
    tuple[float, float, float]
        (azimute, mergulho, rake) em graus.

    Notas
    -----
    # TODO: validar com documentação oficial Isatis.neo
    """
    sign = ISATIS_NEO_SIGN_CONVENTION
    # R = Rz(-a) · Rx(sign·b + c) pois Rx(x)·Rx(y) = Rx(x+y)
    # Simplificação: a composição Rx(sign·b)·Rx(ω) = Rx(sign·b + ω)
    # Decompor R = Rz(-a) · Rx(theta) onde theta = sign·b + ω
    # Não há decomposição única para b e ω separadamente.
    # Usa-se rake=0 e todo o ângulo em mergulho.
    # Extrai-se: -a do Rz e theta do Rx
    r_zx = R @ np.eye(3)  # R aqui
    # Extrai azimute: R = Rz(-a)·Rx(theta) → R[0,2]=sin(-a)*sin(theta) não trivial
    # Abordagem numérica: decompõe como ZX (sem terceiro ângulo)
    # R[2,0]=-sin(theta)*sin(-a)? Vamos usar decomposição ZYX e ajustar.
    # Simplificação prática: rake=0, extrair azimute e mergulho
    # R = Rz(-a) · Rx(theta)
    # R[2,2] = cos(theta)
    theta = np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    sin_theta = np.sin(np.deg2rad(theta))
    if abs(sin_theta) > 1e-10:
        azimute = np.rad2deg(np.arctan2(-R[2, 0], R[2, 1])) % 360.0
    else:
        azimute = 0.0
    mergulho = theta / abs(sign) if sign != 0 else theta
    rake = 0.0
    return float(azimute), float(mergulho), float(rake)


# ---------------------------------------------------------------------------
# Modelo de Blocos
# ---------------------------------------------------------------------------

def isatis_block_to_matrix(
    azimute: float, mergulho: float, rake: float
) -> np.ndarray:
    """Constrói a matriz de rotação do modelo de blocos do Isatis.neo.

    Sequência Z-X-Z (mesma ordem do Leapfrog, sinais a confirmar):
        R = Rz(α) · Rx(β) · Rz(γ)

    # TODO: validar sinais com documentação oficial Isatis.neo

    Parâmetros
    ----------
    azimute : float
        Azimute em graus.
    mergulho : float
        Mergulho em graus.
    rake : float
        Rake em graus.

    Retorna
    -------
    np.ndarray
        Matriz de rotação 3×3.
    """
    # TODO: validar com documentação oficial Isatis.neo — possíveis diferenças de sinal
    return rot_z(azimute) @ rot_x(mergulho) @ rot_z(rake)


def matrix_to_isatis_block(R: np.ndarray) -> tuple[float, float, float]:
    """Decompõe matriz de rotação nos ângulos de modelo de blocos do Isatis.neo.

    Parâmetros
    ----------
    R : np.ndarray, shape (3, 3)
        Matriz de rotação.

    Retorna
    -------
    tuple[float, float, float]
        (azimute, mergulho, rake) em graus.

    Notas
    -----
    # TODO: validar com documentação oficial Isatis.neo
    """
    alpha, beta, gamma = matrix_to_euler_zxz(R)
    return float(alpha), float(beta), float(gamma)
