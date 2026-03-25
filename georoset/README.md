# 🪨 GeoRoset

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

**Conversor de convenções geológicas entre Leapfrog, Isatis.neo e Vulcan.**

GeoRoset resolve o problema de interoperabilidade entre os três principais softwares de geologia de minas: cada um define ângulos de rotação, discos estruturais e elipsoides de variograma com convenções diferentes. Converter manualmente é propenso a erros e pouco documentado — o GeoRoset automatiza e valida essas conversões visualmente.

---

## Comparativo de Convenções

### Discos Estruturais

| Software | Parâmetro 1 | Parâmetro 2 | Observação |
|---|---|---|---|
| **Leapfrog** | Dip Direction (0–360° CW from N) | Dip (0–90°) | Convenção geológica padrão RHR |
| **Isatis.neo** | Azimute (0–360° CW from N) | Dip (0–90°) | Idêntico ao Leapfrog |
| **Vulcan** | Bearing (0–360° CW from N) | Plunge (0–90°) | Bearing = azimute da **normal**, não do mergulho |

### Parâmetros de Variograma

| Software | Sequência | Fórmula |
|---|---|---|
| **Leapfrog** | Azimute → Plunge → Rake (Z-X-Z) | R = Rz(−α) · Rx(−β) · Rz(γ) |
| **Isatis.neo** | Azimute → Mergulho → Rake (Z-X-X) | R = Rz(−α) · Rx(−β) · Rx(ω) ⚠️ |
| **Vulcan** | Bearing → Plunge → Dip (X-Y-Z) | R = Rx(α) · Ry(β) · Rz(γ) |

### Modelo de Blocos

| Software | Parâmetros | Ordem |
|---|---|---|
| **Leapfrog** | Bearing, Plunge, Dip | Z-X-Z: R = Rz(α) · Rx(β) · Rz(γ) |
| **Isatis.neo** | Azimute, Mergulho, Rake | Z-X-Z (sinais a confirmar) ⚠️ |
| **Vulcan** | Bearing, Plunge, Dip | X-Y-Z: R = Rx(α) · Ry(β) · Rz(γ) |

> ⚠️ Convenção do Isatis.neo ainda não totalmente validada com documentação oficial. Ver flag `ISATIS_NEO_SIGN_CONVENTION` em `converters/isatis_neo.py`.

---

## Instalação e execução local

```bash
# 1. Clone o repositório
git clone https://github.com/jessicadamatta/georoset.git
cd georoset

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Execute o app
streamlit run app.py
```

**Requisitos:** Python 3.10+

---

## Deploy no Streamlit Community Cloud

1. Acesse [share.streamlit.io](https://share.streamlit.io) e conecte sua conta GitHub
2. Clique em **New app**
3. Selecione o repositório `georoset` e o arquivo `app.py`
4. Clique em **Deploy**

---

## Estrutura do Projeto

```
georoset/
├── app.py                  # Ponto de entrada Streamlit
├── help_system.py          # Sistema de ajuda integrado
├── requirements.txt
├── README.md
├── docs/
│   └── reference.md        # Referência técnica completa das convenções
├── core/                   # Matemática pura (sem Streamlit)
│   ├── rotations.py        # Matrizes de rotação, Euler, dip↔normal
│   ├── structural.py       # Conversões geológicas (strike/dip/polo)
│   ├── variogram.py        # Utilitários para elipsoide de anisotropia
│   ├── blockmodel.py       # Utilitários para modelo de blocos
│   └── coordinates.py      # Conversões de coordenadas e Z
├── converters/             # Convenções específicas por software
│   ├── leapfrog.py
│   ├── isatis_neo.py
│   └── vulcan.py
├── pages/                  # Páginas do app Streamlit
│   ├── structural_discs.py
│   ├── variogram_params.py
│   ├── block_model.py
│   └── coordinates.py
└── tests/                  # Testes pytest
    ├── test_rotations.py
    ├── test_structural.py
    └── test_converters.py
```

---

## Executando os Testes

```bash
cd georoset
pytest tests/ -v
```

Os testes cobrem:
- Casos fundamentais (disco horizontal, disco vertical para Norte)
- Round-trips Leapfrog ↔ Vulcan com tolerância 1e-6
- Decomposição de matrizes de Euler (ZXZ e XYZ)
- Consistência das normais entre softwares

---

## Como Contribuir

### Adicionando suporte a um novo software

1. Crie `converters/novo_software.py` seguindo o padrão de `leapfrog.py`:
   - Docstrings em português descrevendo a convenção
   - Funções `novo_to_matrix(...)` e `matrix_to_novo(...)` para cada tipo (discos, variograma, blocos)
   - Funções de conversão cruzada: `leapfrog_to_novo_disc`, `novo_to_leapfrog_disc`, etc.

2. Crie `pages/novo_software.py` com a função `render()`:
   - Layout em 2 colunas (entrada + resultado + gráfico de validação)
   - `render_help_button("seção_relevante")`

3. Adicione a seção técnica em `docs/reference.md`:
   - Defina os parâmetros e a sequência de rotações
   - Forneça as equações de conversão para os outros softwares

4. Registre a nova página em `app.py`

5. Adicione testes em `tests/test_converters.py`:
   - Casos de round-trip com tolerância ≤ 1e-6
   - Casos limite (dip=0°, dip=90°, ângulos nulos)

### Validando uma convenção incerta

Se a convenção do software de destino não estiver totalmente documentada:
1. Use a flag `SOFTWARE_SIGN_CONVENTION = -1  # TODO: validar`
2. Adicione `st.warning("⚠️ ...")` na página correspondente
3. Abra um GitHub Issue com os dados de teste

---

## Licença

MIT — ver [LICENSE](LICENSE)

---

*GeoRoset — open-source. Contribuições via [GitHub Issues](https://github.com/jessicadamatta/georoset/issues).*
