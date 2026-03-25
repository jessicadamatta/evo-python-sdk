"""
pages/structural_discs.py — Página de conversão de discos estruturais.

Converte entre as convenções de Leapfrog, Isatis.neo e Vulcan para
discos estruturais (planos geológicos: dip/dip_direction ou bearing/plunge).
"""

import numpy as np
import streamlit as st

try:
    import mplstereonet
    HAS_MPLSTEREONET = True
except ImportError:
    HAS_MPLSTEREONET = False

import matplotlib.pyplot as plt

from converters.leapfrog import leapfrog_to_vulcan_disc, vulcan_to_leapfrog_disc
from converters.leapfrog import leapfrog_to_isatis_disc, isatis_to_leapfrog_disc
from converters.vulcan import vulcan_to_isatis_disc, isatis_to_vulcan_disc
from converters.vulcan import vulcan_disc_to_normal
from converters.leapfrog import leapfrog_disc_to_normal
from core.rotations import dip_dipdirection_to_normal, normal_to_dip_dipdirection


SOFTWARE_OPTIONS = ["Leapfrog / Isatis.neo", "Vulcan"]

# Inicializa session_state
_DEFAULTS = {
    "disc_origem": "Leapfrog / Isatis.neo",
    "disc_destino": "Vulcan",
    "disc_param1": 45.0,
    "disc_param2": 30.0,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _get_input_labels(software: str) -> tuple[str, str]:
    if software == "Vulcan":
        return "Bearing (normal, °)", "Plunge (normal acima horizontal, °)"
    return "Dip Direction (°)", "Dip (°)"


def _to_normal(software: str, p1: float, p2: float) -> np.ndarray:
    if software == "Vulcan":
        return vulcan_disc_to_normal(p1, p2)
    return leapfrog_disc_to_normal(p1, p2)


def _normal_to_dest(normal: np.ndarray, destino: str) -> tuple[float, float, str, str]:
    dip, dip_dir = normal_to_dip_dipdirection(normal)
    if destino == "Vulcan":
        bearing = (dip_dir + 180.0) % 360.0
        plunge = 90.0 - dip
        return bearing, plunge, "Bearing (°)", "Plunge (°)"
    return dip_dir, dip, "Dip Direction (°)", "Dip (°)"


def _stereonet_figure(
    normal_orig: np.ndarray,
    normal_conv: np.ndarray,
    label_orig: str,
    label_conv: str,
) -> plt.Figure:
    """Gera esteronet de Schmidt com os dois polos."""
    dip_o, dd_o = normal_to_dip_dipdirection(normal_orig)
    dip_c, dd_c = normal_to_dip_dipdirection(normal_conv)

    if HAS_MPLSTEREONET:
        fig, ax = mplstereonet.subplots(kind="equal_area")
        ax.pole(dd_o - 90, dip_o, "^b", markersize=10, label=label_orig)
        ax.pole(dd_c - 90, dip_c, "or", markersize=8, label=label_conv)
        ax.grid(True, color="gray", linewidth=0.5)
    else:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_aspect("equal")
        circ = plt.Circle((0, 0), 1, fill=False, color="k")
        ax.add_patch(circ)

        def _pole_xy(dip_deg, dd_deg):
            dip_r = np.deg2rad(dip_deg)
            dd_r = np.deg2rad(dd_deg)
            r = np.tan((np.pi / 2 - dip_r) / 2)
            x = r * np.sin(dd_r)
            y = r * np.cos(dd_r)
            return x, y

        xo, yo = _pole_xy(dip_o, dd_o)
        xc, yc = _pole_xy(dip_c, dd_c)
        ax.plot(xo, yo, "^b", markersize=10, label=label_orig)
        ax.plot(xc, yc, "or", markersize=8, label=label_conv)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.axis("off")

    ax.set_title("Validação: os polos devem se sobrepor", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    return fig


def render():
    """Renderiza a página de conversão de discos estruturais."""
    st.header("🪨 Discos Estruturais")
    st.caption("Conversão de convenções entre Leapfrog/Isatis.neo e Vulcan")

    col_esq, col_dir = st.columns([1, 1])

    with col_esq:
        st.subheader("Parâmetros de Entrada")

        origem = st.selectbox(
            "Software de origem",
            SOFTWARE_OPTIONS,
            key="disc_origem",
        )

        l1, l2 = _get_input_labels(origem)
        p1 = st.number_input(l1, min_value=0.0, max_value=360.0,
                              value=st.session_state.disc_param1,
                              step=1.0, key="disc_param1")
        p2 = st.number_input(l2, min_value=0.0, max_value=90.0,
                              value=st.session_state.disc_param2,
                              step=1.0, key="disc_param2")

        destino = st.selectbox(
            "Software de destino",
            [s for s in SOFTWARE_OPTIONS if s != origem],
            key="disc_destino",
        )

        converter = st.button("🔄 Converter", use_container_width=True)

    with col_dir:
        st.subheader("Resultado")

        if converter or True:  # mostra resultado sempre (atualiza em tempo real)
            normal_orig = _to_normal(origem, p1, p2)
            r1, r2, rl1, rl2 = _normal_to_dest(normal_orig, destino)

            if destino == "Vulcan" and origem != "Vulcan":
                st.warning(
                    "⚠️ Conversão para Vulcan: bearing é o azimute da normal ao plano, "
                    "não da direção de mergulho."
                )

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric(rl1, f"{r1:.2f}°")
            with col_m2:
                st.metric(rl2, f"{r2:.2f}°")

            st.divider()

            # Esteronet de validação
            normal_conv = _to_normal(destino, r1, r2)
            fig = _stereonet_figure(normal_orig, normal_conv, origem, destino)
            st.pyplot(fig)
            plt.close(fig)

    from help_system import render_help_button
    render_help_button("discos", "📖 Como funciona a conversão de discos estruturais?")
