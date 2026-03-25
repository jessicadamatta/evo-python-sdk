"""
pages/block_model.py — Página de conversão de rotação de modelo de blocos.

Converte os ângulos de rotação do modelo de blocos entre Leapfrog,
Isatis.neo e Vulcan, com visualização 3D dos eixos locais.
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go

from converters.leapfrog import leapfrog_block_to_matrix, matrix_to_leapfrog_block
from converters.vulcan import vulcan_block_to_matrix, matrix_to_vulcan_block
from converters.isatis_neo import isatis_block_to_matrix, matrix_to_isatis_block
from core.blockmodel import block_axes

SOFTWARE_OPTIONS = ["Leapfrog", "Isatis.neo", "Vulcan"]

_DEFAULTS = {
    "block_origem": "Leapfrog",
    "block_destino": "Vulcan",
    "block_ang1": 30.0,
    "block_ang2": 20.0,
    "block_ang3": 10.0,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _get_angle_labels(software: str) -> tuple[str, str, str]:
    if software == "Vulcan":
        return "Bearing (°)", "Plunge (°)", "Dip (°)"
    if software == "Isatis.neo":
        return "Azimute (°)", "Mergulho (°)", "Rake (°)"
    return "Bearing (°)", "Plunge (°)", "Dip (°)"


def _to_matrix(software: str, a: float, b: float, c: float) -> np.ndarray:
    if software == "Vulcan":
        return vulcan_block_to_matrix(a, b, c)
    if software == "Isatis.neo":
        return isatis_block_to_matrix(a, b, c)
    return leapfrog_block_to_matrix(a, b, c)


def _from_matrix(software: str, R: np.ndarray) -> tuple[float, float, float]:
    if software == "Vulcan":
        return matrix_to_vulcan_block(R)
    if software == "Isatis.neo":
        return matrix_to_isatis_block(R)
    return matrix_to_leapfrog_block(R)


def _arrow_trace(origin, direction, color, name, scale=0.8):
    """Cria um cone Plotly representando um vetor (seta)."""
    ox, oy, oz = origin
    dx, dy, dz = np.asarray(direction) * scale
    return go.Cone(
        x=[ox + dx], y=[oy + dy], z=[oz + dz],
        u=[dx], v=[dy], w=[dz],
        colorscale=[[0, color], [1, color]],
        showscale=False,
        sizemode="absolute",
        sizeref=0.15,
        name=name,
    )


def _axes_figure(R_orig, R_conv, label_orig, label_conv):
    """Gera figura Plotly com os eixos locais antes e depois da conversão."""
    u_o, v_o, w_o = block_axes(R_orig)
    u_c, v_c, w_c = block_axes(R_conv)

    traces = []
    # Eixos do original
    for vec, color, axis in [(u_o, "blue", "U"), (v_o, "green", "V"), (w_o, "cyan", "W")]:
        traces.append(go.Scatter3d(
            x=[0, vec[0]], y=[0, vec[1]], z=[0, vec[2]],
            mode="lines",
            line=dict(color=color, width=5),
            name=f"{axis} {label_orig}",
        ))
    # Eixos do convertido (tracejado)
    for vec, color, axis in [(u_c, "red", "U"), (v_c, "orange", "V"), (w_c, "darkred", "W")]:
        traces.append(go.Scatter3d(
            x=[0, vec[0]], y=[0, vec[1]], z=[0, vec[2]],
            mode="lines",
            line=dict(color=color, width=4, dash="dash"),
            name=f"{axis} {label_conv}",
        ))

    # Eixos de referência
    for dx, dy, dz, lbl in [(1, 0, 0, "N"), (0, 1, 0, "E"), (0, 0, 1, "Z")]:
        traces.append(go.Scatter3d(
            x=[-0.2 * dx, 1.3 * dx], y=[-0.2 * dy, 1.3 * dy], z=[-0.2 * dz, 1.3 * dz],
            mode="lines+text",
            line=dict(color="gray", width=1, dash="dot"),
            text=["", lbl],
            textposition="top center",
            showlegend=False,
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title="Validação: vetores devem apontar na mesma direção",
        scene=dict(
            xaxis_title="X (Leste)", yaxis_title="Y (Norte)", zaxis_title="Z (Cima)",
            xaxis=dict(range=[-1.3, 1.3]),
            yaxis=dict(range=[-1.3, 1.3]),
            zaxis=dict(range=[-1.3, 1.3]),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=450,
    )
    return fig


def render():
    """Renderiza a página de conversão de modelo de blocos."""
    st.header("📦 Modelo de Blocos")
    st.caption("Conversão de ângulos de rotação do grid de blocos")

    col_esq, col_dir = st.columns([1, 1.2])

    with col_esq:
        st.subheader("Entrada")

        origem = st.selectbox("Software de origem", SOFTWARE_OPTIONS, key="block_origem")
        destino = st.selectbox(
            "Software de destino",
            [s for s in SOFTWARE_OPTIONS if s != origem],
            key="block_destino",
        )

        l1, l2, l3 = _get_angle_labels(origem)
        ang1 = st.number_input(l1, value=st.session_state.block_ang1,
                                step=1.0, key="block_ang1")
        ang2 = st.number_input(l2, value=st.session_state.block_ang2,
                                step=1.0, key="block_ang2")
        ang3 = st.number_input(l3, value=st.session_state.block_ang3,
                                step=1.0, key="block_ang3")

        if origem == "Isatis.neo" or destino == "Isatis.neo":
            st.warning(
                "⚠️ Conversão para Isatis.neo: sinais dos ângulos "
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

        R_conv = _to_matrix(destino, ra, rb, rc)
        fig = _axes_figure(R_orig, R_conv, origem, destino)
        st.plotly_chart(fig, use_container_width=True)

    from help_system import render_help_button
    render_help_button("blocos", "📖 Como funciona a rotação de modelo de blocos?")
