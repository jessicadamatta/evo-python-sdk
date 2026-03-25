"""
tests/test_rotations.py — Testes unitários para core/rotations.py

Cobre:
    - Matrizes elementares de rotação (rot_x, rot_y, rot_z)
    - Conversão dip/dip_direction ↔ vetor normal
    - Composição Euler ZXZ e XYZ
    - Decomposição de matrizes (round-trip)
    - Casos de gimbal lock
"""

import numpy as np
import pytest
from core.rotations import (
    rot_x, rot_y, rot_z,
    dip_dipdirection_to_normal,
    normal_to_dip_dipdirection,
    euler_zxz_to_matrix,
    euler_xyz_to_matrix,
    matrix_to_euler_zxz,
    matrix_to_euler_xyz,
)

TOL = 1e-10  # tolerância numérica geral


# ---------------------------------------------------------------------------
# Matrizes elementares
# ---------------------------------------------------------------------------

class TestRotX:
    def test_identity_at_zero(self):
        np.testing.assert_allclose(rot_x(0), np.eye(3), atol=TOL)

    def test_90_degrees(self):
        R = rot_x(90)
        expected = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
        np.testing.assert_allclose(R, expected, atol=TOL)

    def test_orthogonal(self):
        R = rot_x(37.5)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=TOL)

    def test_det_one(self):
        assert abs(np.linalg.det(rot_x(53.2)) - 1.0) < TOL

    def test_inverse_is_transpose(self):
        R = rot_x(45)
        np.testing.assert_allclose(R @ rot_x(-45), np.eye(3), atol=TOL)


class TestRotY:
    def test_identity_at_zero(self):
        np.testing.assert_allclose(rot_y(0), np.eye(3), atol=TOL)

    def test_90_degrees(self):
        R = rot_y(90)
        expected = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
        np.testing.assert_allclose(R, expected, atol=TOL)

    def test_orthogonal(self):
        R = rot_y(123.0)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=TOL)


class TestRotZ:
    def test_identity_at_zero(self):
        np.testing.assert_allclose(rot_z(0), np.eye(3), atol=TOL)

    def test_90_degrees(self):
        R = rot_z(90)
        expected = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
        np.testing.assert_allclose(R, expected, atol=TOL)

    def test_full_rotation(self):
        np.testing.assert_allclose(rot_z(360), np.eye(3), atol=TOL)


# ---------------------------------------------------------------------------
# dip/dip_direction ↔ vetor normal
# ---------------------------------------------------------------------------

class TestDipNormalConversion:
    def test_horizontal_plane(self):
        """Disco horizontal (dip=0): normal = (0, 0, 1)."""
        n = dip_dipdirection_to_normal(0, 0)
        np.testing.assert_allclose(n, [0, 0, 1], atol=TOL)

    def test_horizontal_any_direction(self):
        """Disco horizontal é independente da direção."""
        for phi in [0, 45, 90, 180, 270]:
            n = dip_dipdirection_to_normal(0, phi)
            np.testing.assert_allclose(n, [0, 0, 1], atol=TOL)

    def test_vertical_north(self):
        """Disco vertical para Norte (dip=90, dir=0): normal = (0, -1, 0)."""
        n = dip_dipdirection_to_normal(90, 0)
        np.testing.assert_allclose(n, [0, -1, 0], atol=TOL)

    def test_vertical_east(self):
        """Disco vertical para Leste (dip=90, dir=90): normal = (1, 0, 0)."""
        n = dip_dipdirection_to_normal(90, 90)
        np.testing.assert_allclose(n, [1, 0, 0], atol=TOL)

    def test_45_north(self):
        """45° para Norte: normal = (0, -√2/2, √2/2)."""
        n = dip_dipdirection_to_normal(45, 0)
        np.testing.assert_allclose(n, [0, -np.sqrt(2) / 2, np.sqrt(2) / 2], atol=TOL)

    def test_unit_length(self):
        """Normal deve ser vetor unitário."""
        for dip, ddir in [(0, 0), (45, 45), (90, 180), (30, 270)]:
            n = dip_dipdirection_to_normal(dip, ddir)
            assert abs(np.linalg.norm(n) - 1.0) < TOL

    def test_round_trip(self):
        """Round-trip: dip/dir → normal → dip/dir deve ser idêntico."""
        cases = [(0, 0), (45, 30), (90, 0), (90, 90), (60, 270), (30, 135)]
        for dip, ddir in cases:
            n = dip_dipdirection_to_normal(dip, ddir)
            dip2, ddir2 = normal_to_dip_dipdirection(n)
            assert abs(dip2 - dip) < 1e-8, f"dip mismatch: {dip} vs {dip2}"
            # Para dip=0, dip_direction é indeterminado
            if dip > 1e-6:
                assert abs(ddir2 - ddir) < 1e-6 or abs(abs(ddir2 - ddir) - 360) < 1e-6, \
                    f"ddir mismatch: {ddir} vs {ddir2}"


# ---------------------------------------------------------------------------
# Euler ZXZ
# ---------------------------------------------------------------------------

class TestEulerZXZ:
    def test_identity(self):
        R = euler_zxz_to_matrix(0, 0, 0)
        np.testing.assert_allclose(R, np.eye(3), atol=TOL)

    def test_known_matrix(self):
        alpha, beta, gamma = 30, 45, 60
        R = euler_zxz_to_matrix(alpha, beta, gamma)
        R_expected = rot_z(alpha) @ rot_x(beta) @ rot_z(gamma)
        np.testing.assert_allclose(R, R_expected, atol=TOL)

    def test_round_trip(self):
        """Round-trip: ângulos → matrix → ângulos → matrix."""
        for alpha, beta, gamma in [(30, 45, 60), (10, 90, 20), (0, 0, 0), (180, 90, 270)]:
            R = euler_zxz_to_matrix(alpha, beta, gamma)
            a2, b2, g2 = matrix_to_euler_zxz(R)
            R2 = euler_zxz_to_matrix(a2, b2, g2)
            np.testing.assert_allclose(R2, R, atol=1e-8,
                                       err_msg=f"ZXZ round-trip falhou para ({alpha},{beta},{gamma})")

    def test_orthogonal(self):
        R = euler_zxz_to_matrix(37, 53, 89)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=TOL)


# ---------------------------------------------------------------------------
# Euler XYZ
# ---------------------------------------------------------------------------

class TestEulerXYZ:
    def test_identity(self):
        R = euler_xyz_to_matrix(0, 0, 0)
        np.testing.assert_allclose(R, np.eye(3), atol=TOL)

    def test_known_matrix(self):
        alpha, beta, gamma = 20, 30, 40
        R = euler_xyz_to_matrix(alpha, beta, gamma)
        R_expected = rot_x(alpha) @ rot_y(beta) @ rot_z(gamma)
        np.testing.assert_allclose(R, R_expected, atol=TOL)

    def test_round_trip(self):
        for alpha, beta, gamma in [(20, 30, 40), (0, 0, 0), (45, -45, 90)]:
            R = euler_xyz_to_matrix(alpha, beta, gamma)
            a2, b2, g2 = matrix_to_euler_xyz(R)
            R2 = euler_xyz_to_matrix(a2, b2, g2)
            np.testing.assert_allclose(R2, R, atol=1e-8,
                                       err_msg=f"XYZ round-trip falhou para ({alpha},{beta},{gamma})")

    def test_orthogonal(self):
        R = euler_xyz_to_matrix(11, 22, 33)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=TOL)
