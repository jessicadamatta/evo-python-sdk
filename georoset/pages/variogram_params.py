"""
pages/variogram_params.py — Página de conversão de parâmetros de variograma.

Converte os ângulos de anisotropia do variograma entre Leapfrog,
Isatis.neo e Vulcan, com visualização 3D da elipsoide.
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go

from converters.leapfrog import leapfrog_vario_to_matrix, matrix_to_leapfrog_vario
from converters.vulcan import (
    vulcan_vario_to_matrix, matrix_to_vulcan_vario,
    leapfrog_to_vulcan_vario, vulcan_to_leapfrog_vario,
)
from converters.isatis_neo import isatis_vario_to_matrix, matrix_to_isatis_vario
from core.variogram import ellipsoid_surface_points

SOFTWARE_OPTIONS = ["Leapfrog", "Isatis.neo", "Vulcan"]

_DEFAULTS = {
    "vario_origem": "Leapfrog",
    "vario_destino": "Vulcan",
    "vario_ang1": 30.0,
    "vario_ang2": 20.0,
    "vario_ang3": 10.0,
    "vario_a1": 200.0,
    "vario_a2": 100.0,
    "vario_a3": 50.0,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _get_angle_labels(software: str) -> tuple[str, str, str]:
    if software == "Vulcan":
        return "Bearing (°)", "Plunge (°)", "Dip (°)"
    if software == "Isatis.neo":
        return "Azimute (°)", "Mergulho (°)", "Rake (°)"
    return "Azimute (°)", "Plunge (°)", "Rake (°)"


def _to_matrix(software: str, a1: float, a2: float, a3: float) -> np.ndarray:
    if software == "Vulcan":
        return vulcan_vario_to_matrix(a1, a2, a3)
    if software == "Isatis.neo":
        return isatis_vario_to_matrix(a1, a2, a3)
    return leapfrog_vario_to_matrix(a1, a2, a3)


def _from_matrix(software: str, R: np.ndarray) -> tuple[float, float, float]:
    if software == "Vulcan":
        return matrix_to_vulcan_vario(R)
    if software == "Isatis.neo":
        return matrix_to_isatis_vario(R)
    return matrix_to_leapfrog_vario(R)


def _ellipsoid_trace(R, a1, a2, a3, color, name, opacity=0.5):
    X, Y, Z = ellipsoid_surface_points(R, a1, a2, a3)
    return go.Surface(
        x=X, y=Y, z=Z,
        colorscale=[[0, color], [1, color]],
        showscale=False,
        opacity=opacity,
        name=name,
    )


def _axes_traces(scale=1.2):
    traces = []
    axes = [(1, 0, 0, "X (Leste)"), (0, 1, 0, "Y (Norte)"), (0, 0, 1, "Z (Cima)")]
    for dx, dy, dz, label in axes:
        s = scale
        traces.append(go.Scatter3d(
            x=[-s * dx, s * dx], y=[-s * dy, s * dy], z=[-s * dz, s * dz],
            mode="lines+text",
            line=dict(color="gray", width=2, dash="dash"),
            text=["", label],
            textposition="top center",
            showlegend=False,
        ))
    return traces


def render():
    """Renderiza a página de conversão de parâmetros de variograma."""
    st.header("📡 Parâmetros de Variograma")
    st.caption("Conversão de ângulos de anisotropia entre softwares")

    col_esq, col_dir = st.columns([1, 1.2])

    with col_esq:
        st.subheader("Entrada")

        origem = st.selectbox("Software de origem", SOFTWARE_OPTIONS, key="vario_origem")
        destino = st.selectbox(
            "Software de destino",
            [s for s in SOFTWARE_OPTIONS if s != origem],
            key="vario_destino",
        )

        l1, l2, l3 = _get_angle_labels(origem)
        ang1 = st.number_input(l1, value=st.session_state.vario_ang1,
                                step=1.0, key="vario_ang1")
        ang2 = st.number_input(l2, value=st.session_state.vario_ang2,
                                step=1.0, key="vario_ang2")
        ang3 = st.number_input(l3, value=st.session_state.vario_ang3,
                                step=1.0, key="vario_ang3")

        st.divider()
        st.markdown("**Alcances**")
        a1 = st.number_input("a1 (maior alcance)", value=st.session_state.vario_a1,
                              min_value=1.0, step=10.0, key="vario_a1")
        a2 = st.number_input("a2 (alcance intermediário)", value=st.session_state.vario_a2,
                              min_value=1.0, step=10.0, key="vario_a2")
        a3 = st.number_input("a3 (menor alcance)", value=st.session_state.vario_a3,
                              min_value=1.0, step=10.0, key="vario_a3")

        if origem == "Isatis.neo" or destino == "Isatis.neo":
            st.warning(
                "⚠️ Conversão para Isatis.neo: sinal do ângulo de mergulho "
                "a confirmar com documentação oficial."
            )

    with col_dir:
        st.subheader("Resultado")

        R_orig = _to_matrix(origem, ang1, ang2, ang3)
        ra, rb, rc = _from_matrix(destino, R_orig)
        dl1, dl2, dl3 = _get_angle_labels(destino)

        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            st.metric(dl1, f"{ra:.2f}°")
        with col_r2:
            st.metric(dl2, f"{rb:.2f}°")
        with col_r3:
            st.metric(dl3, f"{rc:.2f}°")

        st.divider()

        # Elipsoide 3D
        R_conv = _to_matrix(destino, ra, rb, rc)
        traces = _axes_traces(scale=max(a1, a2, a3) * 1.2)
        traces.append(_ellipsoid_trace(R_orig, a1, a2, a3, "blue", f"Original ({origem})", 0.4))
        traces.append(_ellipsoid_trace(R_conv, a1, a2, a3, "red", f"Convertido ({destino})", 0.3))

        fig = go.Figure(data=traces)
        fig.update_layout(
            title="Validação: as elipsoides devem coincidir",
            scene=dict(
                xaxis_title="X (Leste)",
                yaxis_title="Y (Norte)",
                zaxis_title="Z (Cima)",
                aspectmode="data",
            ),
            margin=dict(l=0, r=0, t=40, b=0),
            height=450,
        )
        st.plotly_chart(fig, use_container_width=True)

    from help_system import render_help_button
    render_help_button("variograma", "📖 Como funciona a conversão de variogramas?")
