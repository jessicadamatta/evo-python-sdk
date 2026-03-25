"""
conftest.py — Configuração do pytest para o GeoRoset.

Adiciona o diretório raiz do projeto ao sys.path para que
os módulos core/ e converters/ possam ser importados diretamente.
"""
import sys
from pathlib import Path

# Garante que a raiz do projeto (pasta georoset/) esteja no PATH
sys.path.insert(0, str(Path(__file__).parent))
