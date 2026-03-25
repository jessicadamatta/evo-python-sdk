"""
tests/test_converters.py — Testes unitários para os módulos converters/

Casos obrigatórios:
    - Disco horizontal (dip=0): normal = (0, 0, 1)
    - Disco vertical para Norte (dip=90, dir=0): normal = (0, -1, 0)
    - Round-trip Leapfrog → Vulcan → Leapfrog (discos): tolerância 1e-6
    - Round-trip variograma Leapfrog ↔ Vulcan
    - Round-trip modelo de blocos Leapfrog ↔ Vulcan
"""

import numpy as np
import pytest

from converters.leapfrog import (
    leapfrog_disc_to_normal,
    leapfrog_to_vulcan_disc,
    vulcan_to_leapfrog_disc,
    leapfrog_to_isatis_disc,
    isatis_to_leapfrog_disc,
    leapfrog_vario_to_matrix,
    matrix_to_leapfrog_vario,
    leapfrog_block_to_matrix,
    matrix_to_leapfrog_block,
)
from converters.vulcan import (
    vulcan_disc_to_normal,
    leapfrog_to_vulcan_disc as lf_to_v_disc,
    vulcan_to_leapfrog_disc as v_to_lf_disc,
    vulcan_vario_to_matrix,
    matrix_to_vulcan_vario,
    vulcan_block_to_matrix,
    matrix_to_vulcan_block,
    leapfrog_to_vulcan_vario,
    vulcan_to_leapfrog_vario,
    leapfrog_to_vulcan_block,
    vulcan_to_leapfrog_block,
)
from converters.isatis_neo import (
    isatis_disc_to_normal,
    isatis_to_vulcan_disc,
    vulcan_to_isatis_disc,
    leapfrog_to_isatis_disc as lf_to_isatis,
)
from core.rotations import dip_dipdirection_to_normal

TOL_NORMAL = 1e-6  # tolerância exigida pela tarefa


# ---------------------------------------------------------------------------
# Casos de disco estrutural — normal vector
# ---------------------------------------------------------------------------

class TestDiscNormalCases:
    def test_horizontal_disc_leapfrog(self):
        """Disco horizontal (dip=0): normal = (0, 0, 1)."""
        n = leapfrog_disc_to_normal(0, 0)  # qualquer dip_direction, dip=0
        np.testing.assert_allclose(n, [0, 0, 1], atol=TOL_NORMAL)

    def test_horizontal_disc_vulcan(self):
        """Disco horizontal em Vulcan (plunge=90): normal = (0, 0, 1)."""
        n = vulcan_disc_to_normal(0, 90)  # bearing qualquer, plunge=90
        np.testing.assert_allclose(n, [0, 0, 1], atol=TOL_NORMAL)

    def test_horizontal_disc_isatis(self):
        """Disco horizontal em Isatis.neo: normal = (0, 0, 1)."""
        n = isatis_disc_to_normal(0, 0)
        np.testing.assert_allclose(n, [0, 0, 1], atol=TOL_NORMAL)

    def test_vertical_north_leapfrog(self):
        """Disco vertical para Norte (dip=90, dir=0): normal = (0, -1, 0)."""
        n = leapfrog_disc_to_normal(0, 90)  # dip_direction=0, dip=90
        np.testing.assert_allclose(n, [0, -1, 0], atol=TOL_NORMAL)

    def test_vertical_north_vulcan(self):
        """Disco vertical para Norte em Vulcan: bearing=180, plunge=0."""
        n = vulcan_disc_to_normal(180, 0)
        np.testing.assert_allclose(n, [0, -1, 0], atol=TOL_NORMAL)

    def test_vertical_east_leapfrog(self):
        """Disco vertical para Leste (dip=90, dir=90): normal = (1, 0, 0)."""
        n = leapfrog_disc_to_normal(90, 90)
        np.testing.assert_allclose(n, [1, 0, 0], atol=TOL_NORMAL)

    def test_45_north_leapfrog(self):
        """45° para Norte: normal = (0, -√2/2, √2/2)."""
        n = leapfrog_disc_to_normal(0, 45)
        expected = np.array([0, -np.sqrt(2) / 2, np.sqrt(2) / 2])
        np.testing.assert_allclose(n, expected, atol=TOL_NORMAL)


# ---------------------------------------------------------------------------
# Round-trips de discos estruturais
# ---------------------------------------------------------------------------

class TestDiscRoundTrips:
    @pytest.mark.parametrize("dip_direction,dip", [
        (0, 0), (0, 90), (45, 45), (90, 90), (180, 30), (270, 60),
    ])
    def test_leapfrog_vulcan_leapfrog_disc(self, dip_direction, dip):
        """Round-trip Leapfrog → Vulcan → Leapfrog (discos): tolerância 1e-6."""
        bearing, plunge = leapfrog_to_vulcan_disc(dip_direction, dip)
        dd2, dip2 = vulcan_to_leapfrog_disc(bearing, plunge)
        assert abs(dip2 - dip) < TOL_NORMAL, f"dip: {dip} vs {dip2}"
        assert abs(dd2 % 360 - dip_direction % 360) < TOL_NORMAL or dip < 1e-6, \
            f"dip_direction: {dip_direction} vs {dd2}"

    @pytest.mark.parametrize("dip_direction,dip", [
        (0, 0), (0, 90), (90, 45), (180, 30),
    ])
    def test_leapfrog_isatis_leapfrog_disc(self, dip_direction, dip):
        """Round-trip Leapfrog → Isatis.neo → Leapfrog (discos)."""
        az, d = leapfrog_to_isatis_disc(dip_direction, dip)
        dd2, dip2 = isatis_to_leapfrog_disc(az, d)
        assert abs(dip2 - dip) < TOL_NORMAL
        assert abs(dd2 - dip_direction) < TOL_NORMAL

    @pytest.mark.parametrize("bearing,plunge", [
        (0, 90), (180, 0), (270, 0), (90, 45),
    ])
    def test_vulcan_isatis_vulcan_disc(self, bearing, plunge):
        """Round-trip Vulcan → Isatis.neo → Vulcan (discos)."""
        az, dip = vulcan_to_isatis_disc(bearing, plunge)
        b2, p2 = isatis_to_vulcan_disc(az, dip)
        assert abs(b2 - bearing) < TOL_NORMAL
        assert abs(p2 - plunge) < TOL_NORMAL

    @pytest.mark.parametrize("dip_direction,dip", [
        (0, 0), (45, 45), (90, 90), (180, 30), (270, 60),
    ])
    def test_normal_consistency(self, dip_direction, dip):
        """Normal via Leapfrog e via Vulcan (round-trip) devem coincidir."""
        n_lf = leapfrog_disc_to_normal(dip_direction, dip)
        bearing, plunge = leapfrog_to_vulcan_disc(dip_direction, dip)
        n_v = vulcan_disc_to_normal(bearing, plunge)
        np.testing.assert_allclose(n_lf, n_v, atol=TOL_NORMAL,
                                   err_msg=f"Normal mismatch para dd={dip_direction}, dip={dip}")


# ---------------------------------------------------------------------------
# Round-trips de variograma
# ---------------------------------------------------------------------------

class TestVarioRoundTrips:
    @pytest.mark.parametrize("a1,a2,a3", [
        (0, 0, 0), (30, 20, 10), (45, 45, 0),
    ])
    def test_leapfrog_vulcan_leapfrog_vario(self, a1, a2, a3):
        """Round-trip variograma Leapfrog → Vulcan → Leapfrog."""
        R_orig = leapfrog_vario_to_matrix(a1, a2, a3)
        bv, pv, dv = leapfrog_to_vulcan_vario(a1, a2, a3)
        a1r, a2r, a3r = vulcan_to_leapfrog_vario(bv, pv, dv)
        R_rtrip = leapfrog_vario_to_matrix(a1r, a2r, a3r)
        np.testing.assert_allclose(R_rtrip, R_orig, atol=1e-6,
                                   err_msg=f"Vario round-trip falhou para ({a1},{a2},{a3})")

    @pytest.mark.parametrize("b,p,d", [
        (0, 0, 0), (20, 30, 40), (45, 0, 0),
    ])
    def test_vulcan_leapfrog_vulcan_vario(self, b, p, d):
        """Round-trip variograma Vulcan → Leapfrog → Vulcan."""
        R_orig = vulcan_vario_to_matrix(b, p, d)
        a1, a2, a3 = vulcan_to_leapfrog_vario(b, p, d)
        b2, p2, d2 = leapfrog_to_vulcan_vario(a1, a2, a3)
        R_rtrip = vulcan_vario_to_matrix(b2, p2, d2)
        np.testing.assert_allclose(R_rtrip, R_orig, atol=1e-6,
                                   err_msg=f"Vario vulcan round-trip falhou para ({b},{p},{d})")


# ---------------------------------------------------------------------------
# Round-trips de modelo de blocos
# ---------------------------------------------------------------------------

class TestBlockRoundTrips:
    @pytest.mark.parametrize("b,p,d", [
        (0, 0, 0), (30, 20, 10), (45, 45, 0),
    ])
    def test_leapfrog_vulcan_leapfrog_block(self, b, p, d):
        """Round-trip modelo de blocos Leapfrog → Vulcan → Leapfrog."""
        R_orig = leapfrog_block_to_matrix(b, p, d)
        bv, pv, dv = leapfrog_to_vulcan_block(b, p, d)
        b2, p2, d2 = vulcan_to_leapfrog_block(bv, pv, dv)
        R_rtrip = leapfrog_block_to_matrix(b2, p2, d2)
        np.testing.assert_allclose(R_rtrip, R_orig, atol=1e-6,
                                   err_msg=f"Block round-trip falhou para ({b},{p},{d})")

    @pytest.mark.parametrize("b,p,d", [
        (0, 0, 0), (20, 30, 40), (10, 0, 80),
    ])
    def test_vulcan_leapfrog_vulcan_block(self, b, p, d):
        """Round-trip modelo de blocos Vulcan → Leapfrog → Vulcan."""
        R_orig = vulcan_block_to_matrix(b, p, d)
        b1, p1, d1 = vulcan_to_leapfrog_block(b, p, d)
        b2, p2, d2 = leapfrog_to_vulcan_block(b1, p1, d1)
        R_rtrip = vulcan_block_to_matrix(b2, p2, d2)
        np.testing.assert_allclose(R_rtrip, R_orig, atol=1e-6,
                                   err_msg=f"Block vulcan round-trip falhou para ({b},{p},{d})")
