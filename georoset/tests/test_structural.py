"""
tests/test_structural.py — Testes unitários para core/structural.py

Cobre:
    - Conversão strike/dip ↔ dip/dip_direction
    - Conversão polo ↔ dip/dip_direction
    - Conversão vetor normal ↔ representações geológicas
    - Round-trips
"""

import numpy as np
import pytest
from core.structural import (
    strike_dip_to_dip_dipdirection,
    dip_dipdirection_to_strike_dip,
    dip_dipdirection_to_pole,
    pole_to_dip_dipdirection,
    normal_to_strike_dip,
    strike_dip_to_normal,
)

TOL = 1e-8


class TestStrikeDipConversion:
    def test_rhr_basic(self):
        """Strike 0° (Norte) → dip_direction 90° (Leste) pela RHR."""
        dip, dd = strike_dip_to_dip_dipdirection(0, 45, rhr=True)
        assert abs(dip - 45) < TOL
        assert abs(dd - 90) < TOL

    def test_rhr_east(self):
        """Strike 90° (Leste) → dip_direction 180° (Sul) pela RHR."""
        dip, dd = strike_dip_to_dip_dipdirection(90, 30, rhr=True)
        assert abs(dip - 30) < TOL
        assert abs(dd - 180) < TOL

    def test_inverse_rhr(self):
        """Round-trip: dip/dir → strike/dip → dip/dir."""
        for dip, dd in [(45, 90), (30, 180), (60, 270), (0, 0)]:
            s, d2 = dip_dipdirection_to_strike_dip(dip, dd, rhr=True)
            d3, dd3 = strike_dip_to_dip_dipdirection(s, d2, rhr=True)
            assert abs(d3 - dip) < TOL
            assert abs(dd3 % 360 - dd % 360) < TOL

    def test_relationship(self):
        """dip_direction = strike + 90° (RHR)."""
        for strike in [0, 45, 90, 180, 270]:
            dip, dd = strike_dip_to_dip_dipdirection(strike, 45, rhr=True)
            assert abs(dd - (strike + 90) % 360) < TOL


class TestPoleConversion:
    def test_horizontal_plane(self):
        """Plano horizontal (dip=0): polo tem plunge=90°."""
        plunge, bearing = dip_dipdirection_to_pole(0, 0)
        assert abs(plunge - 90) < TOL

    def test_vertical_plane(self):
        """Plano vertical (dip=90°): polo tem plunge=0° (horizontal)."""
        plunge, bearing = dip_dipdirection_to_pole(90, 45)
        assert abs(plunge - 0) < TOL

    def test_bearing_equals_dip_direction(self):
        """Bearing do polo = dip_direction."""
        for dd in [0, 90, 180, 270]:
            plunge, bearing = dip_dipdirection_to_pole(45, dd)
            assert abs(bearing - dd) < TOL

    def test_round_trip(self):
        """Round-trip: dip/dir → polo → dip/dir."""
        for dip, dd in [(0, 0), (45, 90), (90, 180), (30, 270)]:
            plunge, bearing = dip_dipdirection_to_pole(dip, dd)
            dip2, dd2 = pole_to_dip_dipdirection(plunge, bearing)
            assert abs(dip2 - dip) < TOL
            assert abs(dd2 % 360 - dd % 360) < TOL


class TestNormalGeologicConversions:
    def test_strike_normal_round_trip(self):
        """Round-trip: normal → strike/dip → normal."""
        n_in = np.array([0, -np.sqrt(2) / 2, np.sqrt(2) / 2])  # dip=45, dir=0
        strike, dip = normal_to_strike_dip(n_in)
        n_out = strike_dip_to_normal(strike, dip)
        np.testing.assert_allclose(n_out, n_in, atol=TOL)

    def test_vertical_north_plane(self):
        """Plano vertical mergulhando para Norte: normal = (0, -1, 0)."""
        n = strike_dip_to_normal(270, 90, rhr=True)  # strike W-E = 270
        # strike=270° → dip_direction = (270+90)%360 = 0° → dip=90
        # normal = sin(90)*sin(0), -sin(90)*cos(0), cos(90) = (0,-1,0)
        np.testing.assert_allclose(n, [0, -1, 0], atol=TOL)
