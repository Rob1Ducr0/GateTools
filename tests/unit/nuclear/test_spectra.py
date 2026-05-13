"""
tests/unit/nuclear/test_spectra.py
=================================
Unitary tests for DiscreteSpectrum & ContinuousSpectrum in spectra.py
"""
import pytest
import pandas as pd
from gatetools.nuclear import EmissionFilter
from gatetools.nuclear.spectra import DiscreteSpectrum, ContinuousSpectrum
from gatetools.nuclear.models import KEV_TO_MEV

class TestDiscreteSpectrum:

    def test_empty_dataframe(self, y90, no_cut_filter):
        result = DiscreteSpectrum(y90, "g").process(pd.DataFrame(), no_cut_filter)
        assert result.empty

    def test_energy_conversion_kev_to_mev(self, y90, no_cut_filter, raw_discrete):
        result = DiscreteSpectrum(y90, "g").process(raw_discrete, no_cut_filter)
        assert result["energy"].max() == pytest.approx(300 * KEV_TO_MEV)

    def test_returns_only_energy_and_intensity_columns(self, y90, raw_discrete, no_cut_filter):
        result = DiscreteSpectrum(y90, "g").process(raw_discrete, no_cut_filter)
        assert set(result.columns) == {"energy", "intensity"}

    def test_drop_null_value(self, y90, raw_discrete_with_null, no_cut_filter):
        result = DiscreteSpectrum(y90, "g").process(raw_discrete_with_null, no_cut_filter)
        assert result.isnull().sum().sum() == 0

    def test_drop_excited_state(self, y90, raw_discrete_with_excited, no_cut_filter):
        """
        Excited emission from Y90 metastable with intensity of 80.0 must be removed from results
        """
        result = DiscreteSpectrum(y90, "g").process(raw_discrete_with_excited, no_cut_filter)
        assert 80.0 not in result["intensity"]

    def test_keep_excited_state_for_metastable(self, y90m, raw_discrete_with_excited, no_cut_filter):
        result = DiscreteSpectrum(y90m, "g").process(raw_discrete_with_excited, no_cut_filter)
        assert set([ 80.0,  15.0,   5.0]) == set(result["intensity"])
 
    def test_base_intensity_registered_in_filter(self, y90, raw_discrete, no_cut_filter):
        DiscreteSpectrum(y90, "g").process(raw_discrete, no_cut_filter)
        assert no_cut_filter._base_intensity["g"] == pytest.approx(100.0)
 
    def test_cut_intensity_registered_in_filter(self, y90, raw_discrete, no_cut_filter):
        DiscreteSpectrum(y90, "g").process(raw_discrete, no_cut_filter)
        # Sans coupure, cut_intensity == base_intensity
        assert no_cut_filter._cut_intensity["g"] == pytest.approx(100.0)

    def test_intensity_cut_applied(self, y90, raw_discrete):
        f = EmissionFilter(i_cut=0, e_cut=200)
        result = DiscreteSpectrum(y90, "g").process(raw_discrete, f)
        assert (result["energy"] > 200.0).all()
        
class TestContinuousSpectrum:
    pass
