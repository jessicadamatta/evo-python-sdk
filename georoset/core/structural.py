"""
core/structural.py — Conversões entre representações de planos estruturais.

Convenções suportadas:
    - Dip / Dip Direction (mergulho + direção de mergulho)
    - Strike / Dip (greve + mergulho, regra da mão direita)
    - Polo (dip, dip_direction do polo → oposto ao vetor normal)
    - Vetor normal unitário (X=Leste, Y=Norte, Z=Cima)

Sistema de coordenadas interno: X=Leste, Y=Norte, Z=Cima (dextrogiro).
"""

import numpy as np
from core.rotations import dip_dipdirection_to_normal, normal_to_dip_dipdirection


# ---------------------------------------------------------------------------
# Strike / Dip ↔ Dip / Dip Direction
# ---------------------------------------------------------------------------

def strike_dip_to_dip_dipdirection(
    strike: float, dip: float, rhr: bool = True
) -> tuple[float, float]:
    """Converte greve + mergulho em direção de mergulho + mergulho.

    Parâmetros
    ----------
    strike : float
        Azimute da greve em graus [0, 360). Medido CW a partir do Norte.
    dip : float
        Ângulo de mergulho em graus [0, 90].
    rhr : bool, opcional
        Se True (padrão), usa a Regra da Mão Direita (RHR):
        dip_direction = strike + 90°.
        Se False, dip_direction = strike - 90° (mão esquerda).

    Retorna
    -------
    tuple[float, float]
        (dip, dip_direction) em graus.
    """
    if rhr:
        dip_direction = (strike + 90.0) % 360.0
    else:
        dip_direction = (strike - 90.0) % 360.0
    return float(dip), float(dip_direction)


def dip_dipdirection_to_strike_dip(
    dip: float, dip_direction: float, rhr: bool = True
) -> tuple[float, float]:
    """Converte direção de mergulho + mergulho em greve + mergulho.

    Parâmetros
    ----------
    dip : float
        Ângulo de mergulho em graus [0, 90].
    dip_direction : float
        Direção de mergulho em graus [0, 360).
    rhr : bool, opcional
        Se True (padrão), usa a Regra da Mão Direita:
        strike = dip_direction - 90°.

    Retorna
    -------
    tuple[float, float]
        (strike, dip) em graus.
    """
    if rhr:
        strike = (dip_direction - 90.0) % 360.0
    else:
        strike = (dip_direction + 90.0) % 360.0
    return float(strike), float(dip)


# ---------------------------------------------------------------------------
# Polo ↔ Dip / Dip Direction
# ---------------------------------------------------------------------------

def dip_dipdirection_to_pole(
    dip: float, dip_direction: float
) -> tuple[float, float]:
    """Converte dip/dip_direction no polo do plano (plunge/bearing do polo).

    O polo é o ponto de interseção da normal ao plano com a esfera unitária.
    Na projeção estereográfica (hemisfério inferior), o polo é representado
    como um ponto.

    Parâmetros
    ----------
    dip : float
        Mergulho do plano em graus [0, 90].
    dip_direction : float
        Direção de mergulho em graus [0, 360).

    Retorna
    -------
    tuple[float, float]
        (plunge_polo, bearing_polo) em graus.
        plunge_polo: mergulho do polo abaixo do horizontal [0, 90].
        bearing_polo: azimute do polo [0, 360).

    Observação
    ----------
    O polo representa a direção DOWNWARD da normal ao plano
    (convenção do hemisfério inferior do esteronet).
    """
    # O polo downward aponta no sentido oposto à normal upward
    # Normal upward tem bearing=(dip_dir+180°)%360°, plunge_up=90°-dip
    # Polo downward: bearing=dip_dir, plunge=90°-dip
    plunge_polo = 90.0 - dip
    bearing_polo = dip_direction % 360.0
    return float(plunge_polo), float(bearing_polo)


def pole_to_dip_dipdirection(
    plunge_polo: float, bearing_polo: float
) -> tuple[float, float]:
    """Converte polo (plunge/bearing) em dip/dip_direction.

    Inverso de ``dip_dipdirection_to_pole``.

    Parâmetros
    ----------
    plunge_polo : float
        Mergulho do polo abaixo do horizontal em graus [0, 90].
    bearing_polo : float
        Azimute do polo em graus [0, 360).

    Retorna
    -------
    tuple[float, float]
        (dip, dip_direction) em graus.
    """
    dip = 90.0 - plunge_polo
    dip_direction = bearing_polo % 360.0
    return float(dip), float(dip_direction)


# ---------------------------------------------------------------------------
# Vetor normal ↔ representações geológicas
# ---------------------------------------------------------------------------

def normal_to_strike_dip(
    normal_vector: np.ndarray, rhr: bool = True
) -> tuple[float, float]:
    """Converte vetor normal em (strike, dip).

    Parâmetros
    ----------
    normal_vector : array-like, shape (3,)
        Vetor normal no sistema X=Leste, Y=Norte, Z=Cima.
    rhr : bool, opcional
        Regra da Mão Direita (padrão: True).

    Retorna
    -------
    tuple[float, float]
        (strike, dip) em graus.
    """
    dip, dip_dir = normal_to_dip_dipdirection(normal_vector)
    strike, dip_out = dip_dipdirection_to_strike_dip(dip, dip_dir, rhr=rhr)
    return strike, dip_out


def strike_dip_to_normal(
    strike: float, dip: float, rhr: bool = True
) -> np.ndarray:
    """Converte (strike, dip) em vetor normal unitário.

    Parâmetros
    ----------
    strike : float
        Azimute da greve em graus.
    dip : float
        Mergulho em graus.
    rhr : bool, opcional
        Regra da Mão Direita (padrão: True).

    Retorna
    -------
    np.ndarray
        Vetor normal unitário (nx, ny, nz).
    """
    _, dip_dir = strike_dip_to_dip_dipdirection(strike, dip, rhr=rhr)
    return dip_dipdirection_to_normal(dip, dip_dir)
