"""
pages/coordinates.py — Página de coordenadas de pontos e sondagens.

Permite upload de CSV com colunas X, Y, Z, interpreta a convenção
de Z de acordo com o software de origem, e oferece download do CSV
reformatado.
"""

import io
import streamlit as st
import pandas as pd
import numpy as np

from core.coordinates import depth_to_elevation, validate_xyz_columns

SOFTWARE_OPTIONS = ["Leapfrog", "Isatis.neo", "Vulcan (Z geográfico)", "Vulcan (Z profundidade)"]

_DEFAULTS = {
    "coord_software": "Leapfrog",
    "coord_collar_z": 0.0,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def render():
    """Renderiza a página de coordenadas de pontos e sondagens."""
    st.header("📍 Coordenadas de Pontos e Sondagens")
    st.caption(
        "Reformatação de colunas X/Y/Z entre softwares. "
        "Os três softwares usam o mesmo sistema cartesiano geográfico (X=Leste, Y=Norte, Z=Cota)."
    )

    col_esq, col_dir = st.columns([1, 1.5])

    with col_esq:
        st.subheader("Configuração")

        software = st.selectbox(
            "Software de origem", SOFTWARE_OPTIONS, key="coord_software"
        )

        uploaded_file = st.file_uploader(
            "Carregar CSV com colunas X, Y, Z",
            type=["csv"],
            help="O arquivo deve ter colunas nomeadas X, Y e Z.",
        )

        if "Profundidade" in software:
            collar_z = st.number_input(
                "Cota Z do colar (m)",
                value=st.session_state.coord_collar_z,
                step=1.0,
                key="coord_collar_z",
                help="Elevação do colar da sondagem para conversão de profundidade em cota.",
            )
        else:
            collar_z = 0.0

        st.info(
            "🔭 Reprojeção de datum (SAD69/SIRGAS 2000/UTM) em desenvolvimento."
        )

    with col_dir:
        st.subheader("Pré-visualização e Download")

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
            except Exception as e:
                st.error(f"Erro ao ler o arquivo: {e}")
                return

            errors = validate_xyz_columns(df)
            if errors:
                for err in errors:
                    st.error(err)
                return

            df_out = df.copy()

            if "Profundidade" in software:
                # Converte Z de profundidade (positivo para baixo) em cota (positivo para cima)
                df_out["Z"] = depth_to_elevation(df["Z"].astype(float), collar_z)
                st.info(
                    f"Coluna Z convertida: profundidade → cota "
                    f"(Z_geo = {collar_z:.1f} − profundidade)"
                )

            st.dataframe(df_out.head(50), use_container_width=True)
            st.caption(f"Exibindo até 50 linhas. Total: {len(df_out)} registros.")

            # Download
            csv_bytes = df_out.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Baixar CSV reformatado",
                data=csv_bytes,
                file_name="coordenadas_convertidas.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.info("Carregue um arquivo CSV para começar.")

            # Exemplo de formato esperado
            exemplo = pd.DataFrame({
                "X": [368500.0, 368520.0],
                "Y": [7654000.0, 7654010.0],
                "Z": [850.0, 845.0],
                "ID": ["BH001", "BH002"],
            })
            st.caption("Exemplo de formato esperado:")
            st.dataframe(exemplo, use_container_width=True)

    from help_system import render_help_button
    render_help_button("coordenadas", "📖 Convenções de coordenadas por software")
