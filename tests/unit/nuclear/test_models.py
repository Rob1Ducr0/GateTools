"""
tests/unit/nuclear/test_models.py
=================================
Unitary tests for Nuclide in models.py
"""

import pytest
from gatetools.nuclear import Nuclide

class TestNuclide:

    def test_nuclide_id_ground_state(self, y90):
        assert y90.nuclide_id == "90y"

    def test_nuclide_id_metastable(self, tc99m1):
        assert tc99m1.nuclide_id == "99tc"

    def test_nuclide_label_ground_state(self, y90):
        assert y90.label == "Y90"

    def test_nuclide_label_metastable(self, tc99m1):
        assert tc99m1.label == "Tc99m1"
    
    def test_metastable_default_zero(self):
        n = Nuclide(name="y", A=90)
        assert n.metastable == 0

    def test_nuclide_id_lowercase(self):
        """Le symbole doit être en minuscules même si passé en majuscules."""
        assert Nuclide(name="CU", A=64).nuclide_id == "64cu"

    def test_label_capitalizes_name(self):
        assert Nuclide(name="lu", A=177).label == "Lu177"