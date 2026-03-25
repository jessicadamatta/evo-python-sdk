"""
core/rotations.py — Funções de rotação matemática para o GeoRoset.

Sistema de coordenadas padrão interno:
    X = Leste, Y = Norte, Z = Cima (dextrogiro / right-handed)

Ângulos em graus (°) na interface pública; conversão interna para radianos.
Matrizes de rotação seguem a convenção ativa (rotação de vetores, não de eixos).

Referências:
    - Davis, J.C. (2002). Statistics and Data Analysis in Geology, 3rd ed.
    - Isaaks & Srivastava (1989). Applied Geostatistics.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Matrizes elementares de rotação (dextrogiro, ativa)
# ---------------------------------------------------------------------------

def rot_x(angle_deg: float) -> np.ndarray:
    """Retorna a matriz de rotação 3×3 em torno do eixo X.

    Parâmetros
    ----------
    angle_deg : float
        Ângulo de rotação em graus (positivo = sentido anti-horário
        visto do semi-eixo X positivo, ou seja, Y→Z).

    Retorna
    -------
    np.ndarray
        Matriz 3×3 do tipo float64.

    Exemplos
    --------
    >>> rot_x(0)
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])
    >>> rot_x(90)  # Y→Z
    array([[ 1.,  0.,  0.],
           [ 0.,  0., -1.],
           [ 0.,  1.,  0.]])
    """
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [1.0,  0.0,  0.0],
        [0.0,    c,   -s],
        [0.0,    s,    c],
    ])


def rot_y(angle_deg: float) -> np.ndarray:
    """Retorna a matriz de rotação 3×3 em torno do eixo Y.

    Parâmetros
    ----------
    angle_deg : float
        Ângulo de rotação em graus (positivo = sentido anti-horário
        visto do semi-eixo Y positivo, ou seja, Z→X).

    Retorna
    -------
    np.ndarray
        Matriz 3×3 do tipo float64.
    """
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [  c,  0.0,    s],
        [0.0,  1.0,  0.0],
        [ -s,  0.0,    c],
    ])


def rot_z(angle_deg: float) -> np.ndarray:
    """Retorna a matriz de rotação 3×3 em torno do eixo Z.

    Parâmetros
    ----------
    angle_deg : float
        Ângulo de rotação em graus (positivo = sentido anti-horário
        visto do semi-eixo Z positivo, ou seja, X→Y).

    Retorna
    -------
    np.ndarray
        Matriz 3×3 do tipo float64.

    Observação
    ----------
    Em azimutes geográficos (sentido horário a partir do Norte),
    um azimute α corresponde a rot_z(-α) no sistema X=Leste, Y=Norte.
    """
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [  c,   -s,  0.0],
        [  s,    c,  0.0],
        [0.0,  0.0,  1.0],
    ])


# ---------------------------------------------------------------------------
# Conversão dip/dip_direction ↔ vetor normal
# ---------------------------------------------------------------------------

def dip_dipdirection_to_normal(dip: float, dip_direction: float) -> np.ndarray:
    """Converte mergulho + direção de mergulho em vetor normal unitário.

    Convenção geológica padrão (RHR — Regra da Mão Direita):
        - dip_direction: azimute da direção de mergulho máximo, medido
          no sentido horário a partir do Norte (0–360°).
        - dip: ângulo entre o plano e a horizontal, medido na direção
          de máximo mergulho (0° = horizontal, 90° = vertical).

    Sistema de coordenadas interno: X=Leste, Y=Norte, Z=Cima.

    O vetor normal gerado aponta para o lado de cima do plano
    (semiespaço superior).

    Parâmetros
    ----------
    dip : float
        Mergulho em graus [0, 90].
    dip_direction : float
        Direção de mergulho em graus [0, 360).

    Retorna
    -------
    np.ndarray
        Vetor normal unitário (nx, ny, nz) em float64.

    Exemplos
    --------
    >>> dip_dipdirection_to_normal(0, 0)   # plano horizontal
    array([0., 0., 1.])
    >>> dip_dipdirection_to_normal(90, 0)  # plano vertical, mergulha para Norte
    array([ 0., -1.,  0.])
    """
    d = np.deg2rad(dip)
    phi = np.deg2rad(dip_direction)
    nx = np.sin(d) * np.sin(phi)
    ny = -np.sin(d) * np.cos(phi)
    nz = np.cos(d)
    return np.array([nx, ny, nz])


def normal_to_dip_dipdirection(normal_vector: np.ndarray) -> tuple[float, float]:
    """Converte vetor normal unitário em (dip, dip_direction) em graus.

    Inverso de ``dip_dipdirection_to_normal``. O vetor de entrada
    não precisa ser unitário (será normalizado internamente).

    Parâmetros
    ----------
    normal_vector : array-like, shape (3,)
        Vetor normal ao plano no sistema X=Leste, Y=Norte, Z=Cima.
        Deve apontar para o semiespaço superior (nz >= 0 para dip <= 90°).

    Retorna
    -------
    tuple[float, float]
        (dip, dip_direction) em graus.
        dip ∈ [0, 90], dip_direction ∈ [0, 360).

    Observação
    ----------
    Para planos verticais (dip=90°), a direção de mergulho é determinada
    pela projeção horizontal do vetor normal.
    """
    n = np.asarray(normal_vector, dtype=float)
    n = n / np.linalg.norm(n)
    nx, ny, nz = n

    # Clamp para evitar erros numéricos em arccos
    nz_clamped = np.clip(nz, -1.0, 1.0)
    dip = np.rad2deg(np.arccos(nz_clamped))

    # dip_direction: arctan2 retorna ângulo CCW a partir do eixo X (Leste),
    # mas precisamos do azimute CW a partir do Norte (Y).
    # ny = -sin(dip)*cos(dip_dir) → -ny = sin(dip)*cos(dip_dir)
    # nx = sin(dip)*sin(dip_dir)
    dip_direction = np.rad2deg(np.arctan2(nx, -ny)) % 360.0

    return float(dip), float(dip_direction)


# ---------------------------------------------------------------------------
# Matrizes de Euler compostas
# ---------------------------------------------------------------------------

def euler_zxz_to_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Retorna a matriz de rotação composta pela convenção Z-X-Z (intrínseca).

    A rotação é aplicada na sequência:
        1. Rot Z por alpha
        2. Rot X por beta
        3. Rot Z por gamma

    Fórmula: R = Rz(alpha) · Rx(beta) · Rz(gamma)

    Parâmetros
    ----------
    alpha, beta, gamma : float
        Ângulos de Euler em graus.

    Retorna
    -------
    np.ndarray
        Matriz de rotação 3×3.
    """
    return rot_z(alpha) @ rot_x(beta) @ rot_z(gamma)


def euler_xyz_to_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Retorna a matriz de rotação composta pela convenção X-Y-Z (intrínseca).

    A rotação é aplicada na sequência:
        1. Rot X por alpha
        2. Rot Y por beta
        3. Rot Z por gamma

    Fórmula: R = Rx(alpha) · Ry(beta) · Rz(gamma)

    Parâmetros
    ----------
    alpha, beta, gamma : float
        Ângulos de Euler em graus.

    Retorna
    -------
    np.ndarray
        Matriz de rotação 3×3.
    """
    return rot_x(alpha) @ rot_y(beta) @ rot_z(gamma)


# ---------------------------------------------------------------------------
# Decomposição de matrizes em ângulos de Euler
# ---------------------------------------------------------------------------

def matrix_to_euler_zxz(R: np.ndarray) -> tuple[float, float, float]:
    """Decompõe uma matriz de rotação em ângulos de Euler Z-X-Z.

    Dado R = Rz(alpha) · Rx(beta) · Rz(gamma), extrai (alpha, beta, gamma).

    Parâmetros
    ----------
    R : np.ndarray, shape (3, 3)
        Matriz de rotação ortonormal.

    Retorna
    -------
    tuple[float, float, float]
        (alpha, beta, gamma) em graus.
        alpha ∈ [0, 360), beta ∈ [0, 180], gamma ∈ [0, 360).

    Notas — Gimbal Lock
    -------------------
    Ocorre quando beta = 0° ou beta = 180°. Nesses casos, apenas a soma
    ou diferença (alpha ± gamma) pode ser determinada. Convenção adotada:
    define-se gamma = 0 e toda a rotação é atribuída a alpha.
    """
    R = np.asarray(R, dtype=float)
    # R[2,2] = cos(beta)
    beta_rad = np.arccos(np.clip(R[2, 2], -1.0, 1.0))
    beta = np.rad2deg(beta_rad)

    sin_beta = np.sin(beta_rad)

    if abs(sin_beta) > 1e-10:  # caso geral
        # alpha: arctan2(R[0,2], -R[1,2])  →  R[0,2]=sin(alpha)*sin(beta), R[1,2]=-cos(alpha)*sin(beta)
        alpha = np.rad2deg(np.arctan2(R[0, 2], -R[1, 2])) % 360.0
        # gamma: arctan2(R[2,0], R[2,1])  →  R[2,0]=sin(beta)*sin(gamma), R[2,1]=sin(beta)*cos(gamma)
        gamma = np.rad2deg(np.arctan2(R[2, 0], R[2, 1])) % 360.0
    elif beta < 1.0:  # beta ≈ 0°: apenas alpha+gamma determinado
        gamma = 0.0
        alpha = np.rad2deg(np.arctan2(-R[0, 1], R[0, 0])) % 360.0
    else:  # beta ≈ 180°: apenas alpha-gamma determinado
        gamma = 0.0
        alpha = np.rad2deg(np.arctan2(R[0, 1], -R[0, 0])) % 360.0

    return float(alpha), float(beta), float(gamma)


def matrix_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    """Decompõe uma matriz de rotação em ângulos de Euler X-Y-Z.

    Dado R = Rx(alpha) · Ry(beta) · Rz(gamma), extrai (alpha, beta, gamma).

    Parâmetros
    ----------
    R : np.ndarray, shape (3, 3)
        Matriz de rotação ortonormal.

    Retorna
    -------
    tuple[float, float, float]
        (alpha, beta, gamma) em graus.
        beta ∈ (-90, 90]; alpha, gamma ∈ (-180, 180].

    Notas — Gimbal Lock
    -------------------
    Ocorre quando beta = ±90°. Nesses casos, apenas a soma ou diferença
    (alpha ± gamma) pode ser determinada. Convenção adotada: gamma = 0.
    """
    R = np.asarray(R, dtype=float)
    # R[0,2] = sin(beta)
    sin_beta = np.clip(R[0, 2], -1.0, 1.0)
    beta_rad = np.arcsin(sin_beta)
    beta = np.rad2deg(beta_rad)

    cos_beta = np.cos(beta_rad)

    if abs(cos_beta) > 1e-10:  # caso geral
        alpha = np.rad2deg(np.arctan2(-R[1, 2], R[2, 2]))
        gamma = np.rad2deg(np.arctan2(-R[0, 1], R[0, 0]))
    elif sin_beta > 0:  # beta ≈ +90°: gimbal lock
        gamma = 0.0
        alpha = np.rad2deg(np.arctan2(R[1, 0], R[1, 1]))
    else:  # beta ≈ -90°: gimbal lock
        gamma = 0.0
        alpha = np.rad2deg(np.arctan2(-R[1, 0], R[1, 1]))

    return float(alpha), float(beta), float(gamma)
