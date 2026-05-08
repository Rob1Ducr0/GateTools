"""
tests/unit/nuclear/test_filters.py
=================================
Unitary tests for filters properties in filters.py
"""

import pytest
from gatetools.nuclear import Nuclide, EmissionFilter
import pandas as pd
import numpy as np

class Test_ApplyCuts:

    def test_intensity_cut_removes_row_below_threshold(self, intensity_cut_filter):
        df = pd.DataFrame({"intensity": [0.5, 5, 10], "energy": [1, 2, 3]})
        result = intensity_cut_filter.apply_cuts("g", df, fields="decay_rads")
        assert list(result["intensity"]) == [5, 10]

    def test_energy_cut_removes_row_below_threshold(self, energy_cut_filter):
        df = pd.DataFrame({"intensity": [0.5, 5, 10], "energy": [1, 2, 3]})
        result = energy_cut_filter.apply_cuts("g", df, fields="decay_rads")
        assert list(result["energy"]) == [2, 3]

    def test_no_cut_keeps_all_rows(self, no_cut_filter):
        df = pd.DataFrame({"intensity": [0.5, 5, 10], "energy": [1, 2, 3]})
        result = no_cut_filter.apply_cuts("g", df, fields="decay_rads")
        assert len(result) == 3

    def test_cut_removes_all_rows_returns_empty(self, cut_all_filter):
        df = pd.DataFrame({"intensity": [0.5, 5, 10], "energy": [1, 2, 3]})
        result = cut_all_filter.apply_cuts("g", df, fields="decay_rads")
        assert result.empty

    def test_cut_on_bin_beta_uses_correct_columns(self, intensity_cut_filter):
        """Vérifie que apply_cuts utilise bien dn_de/bin_en pour bin_beta."""
        df = pd.DataFrame({"dn_de": [0.5, 5.0], "bin_en": [0.1, 1.0]})
        result = intensity_cut_filter.apply_cuts("bm", df, fields="bin_beta")
        assert list(result["dn_de"]) == [5.0]

class TestSetBaseIntensity:
 
    def test_discrete_sums_intensity_column(self, no_cut_filter):
        df = pd.DataFrame({"intensity": [80.0, 20.0], "energy": [1.0, 2.0]})
        no_cut_filter.set_base_intensity(df=df, rad_type="g")
        assert no_cut_filter._base_intensity["g"] == pytest.approx(100.0)
 
    def test_beta_single_intensity(self, no_cut_filter):
        df = pd.DataFrame({"bin_en": [0.5], "dn_de": [1.0], "p_energy": [0.0]})
        no_cut_filter.set_base_intensity(df=df, rad_type="bm", beta_intensities={0: 100.0})
        assert no_cut_filter._base_intensity["bm"] == pytest.approx(100.0)
 
    def test_beta_multiple_intensities(self, no_cut_filter):
        df = pd.DataFrame({"bin_en": [0.5, 0.5], "dn_de": [1.0, 1.0], "p_energy": [0.0, 1.0]})
        no_cut_filter.set_base_intensity(df=df, rad_type="bm", beta_intensities={0:60.0, 1:40.0})
        assert no_cut_filter._base_intensity["bm"] == [60.0, 40.0]
 
class TestSetCutIntensity:
 
    def test_discrete_sums_intensity_after_cut(self, no_cut_filter):
        df = pd.DataFrame({"intensity": [80.0, 20.0], "energy": [1.0, 2.0]})
        no_cut_filter.set_cut_intensity(df=df, rad_type="g")
        assert no_cut_filter._cut_intensity["g"] == pytest.approx(100.0)
 
    def test_beta_with_p_energies_uses_spline_integration(self, no_cut_filter, raw_bins):
        '''Avec e_cut=0, le ratio doit être proche de 1.0.'''
        raw_bins["bin_en"] /= 1000  # simuler MeV
        no_cut_filter._base_intensity["bm"] = 100.0
        no_cut_filter.set_cut_intensity(df=raw_bins, rad_type="bm", beta_intensities={0.0: 100.0})
        cut = no_cut_filter._cut_intensity["bm"]
        assert float(cut[0]) == pytest.approx(100.0, rel=0.05)
 
class TestComputeCutFactor:
 
    def test_no_cut_gives_cut_factor_one(self, no_cut_filter):
        df = pd.DataFrame({"intensity": [100.0], "energy": [1.0]})
        no_cut_filter.set_base_intensity(df=df, rad_type="g")
        no_cut_filter.set_cut_intensity(df=df, rad_type="g")
        no_cut_filter.compute_cut_factor()
        assert no_cut_filter._cut_factor == pytest.approx(1.0, rel=1e-3)
 
    def test_emission_factor_equals_total_base_over_100(self, no_cut_filter):
        df = pd.DataFrame({"intensity": [50.0], "energy": [1.0]})
        no_cut_filter.set_base_intensity(df=df, rad_type="g")
        no_cut_filter.set_cut_intensity(df=df, rad_type="g")
        no_cut_filter.compute_cut_factor()
        assert no_cut_filter._emission_factor == pytest.approx(50.0 / 100.0)
 
    def test_properties_are_none_before_compute(self, no_cut_filter):
        assert no_cut_filter._emission_factor is None
        assert no_cut_filter._cut_factor is None
