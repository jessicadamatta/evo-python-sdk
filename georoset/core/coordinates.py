"""
core/coordinates.py — Utilitários de coordenadas de pontos e sondagens.

Os três softwares (Leapfrog, Isatis.neo, Vulcan) usam o mesmo sistema
cartesiano geográfico (X=Leste, Y=Norte, Z=Cota). As diferenças entre
eles são principalmente de formatação de colunas.

Casos que requerem conversão matemática real:
    - Troca de fuso UTM → reprojeção via pyproj
    - SAD69 → SIRGAS 2000 → transformação de datum
    - Coordenadas locais de mina → UTM
    - Z positivo para baixo (ex.: Vulcan sondagens) → Z geográfico

Sistema de coordenadas interno: X=Leste, Y=Norte, Z=Cima (dextrogiro).
"""

import numpy as np


def depth_to_elevation(depth: float | np.ndarray, collar_z: float) -> float | np.ndarray:
    """Converte profundidade (positiva para baixo) em cota Z (positiva para cima).

    Usado para converter sondagens do Vulcan onde Z interno pode ser
    representado como profundidade abaixo do colar.

    Parâmetros
    ----------
    depth : float ou np.ndarray
        Profundidade abaixo do colar (positiva para baixo).
    collar_z : float
        Cota Z (elevação) do colar da sondagem.

    Retorna
    -------
    float ou np.ndarray
        Elevação Z geográfica (positiva para cima).
    """
    return collar_z - depth


def elevation_to_depth(elevation: float | np.ndarray, collar_z: float) -> float | np.ndarray:
    """Converte cota Z (positiva para cima) em profundidade (positiva para baixo).

    Inverso de ``depth_to_elevation``.

    Parâmetros
    ----------
    elevation : float ou np.ndarray
        Elevação Z geográfica (positiva para cima).
    collar_z : float
        Cota Z do colar da sondagem.

    Retorna
    -------
    float ou np.ndarray
        Profundidade abaixo do colar (positiva para baixo).
    """
    return collar_z - elevation


def validate_xyz_columns(df, x_col: str = "X", y_col: str = "Y", z_col: str = "Z") -> list[str]:
    """Verifica se as colunas X, Y, Z existem e são numéricas.

    Parâmetros
    ----------
    df : pandas.DataFrame
        DataFrame a validar.
    x_col, y_col, z_col : str
        Nomes das colunas de coordenadas.

    Retorna
    -------
    list[str]
        Lista de mensagens de erro. Vazia se tudo estiver correto.
    """
    errors = []
    for col in [x_col, y_col, z_col]:
        if col not in df.columns:
            errors.append(f"Coluna '{col}' não encontrada no arquivo.")
        else:
            try:
                df[col].astype(float)
            except (ValueError, TypeError):
                errors.append(f"Coluna '{col}' contém valores não numéricos.")
    return errors
