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

    def test_empty_decay_returns_empty(self, y90, raw_bins, no_cut_filter):
        result = ContinuousSpectrum(y90, "bm").process(pd.DataFrame(), raw_bins, no_cut_filter)
        assert result["bm"].empty
 
    def test_energy_converted_from_kev_to_mev(self, y90, raw_decay_rads_beta, raw_bins, no_cut_filter):
        result = ContinuousSpectrum(y90, "bm").process(raw_decay_rads_beta, raw_bins, no_cut_filter)
        # Les bins vont jusqu'à 2000 keV → 2.0 MeV mais dernire bins de 2 MeV dn_de = 0 donc prends avant dernier bin
        assert result["bm_0"]["bin_en"].max() == pytest.approx(1.9591836733, rel=1e-2)
 
    def test_returns_only_bin_en_and_dn_de_columns(self, y90, raw_decay_rads_beta, raw_bins, no_cut_filter):
        result = ContinuousSpectrum(y90, "bm").process(raw_decay_rads_beta, raw_bins, no_cut_filter)
        assert set(result["bm_0"].columns) == {"bin_en", "dn_de"}
 
    def test_ground_state_keeps_only_p_energy_zero(self, y90, raw_decay_rads_beta, raw_bins_multistate, no_cut_filter):
        """Pour un nucléide non-métastable, seuls les bins p_energy==0 sont gardés."""
        result = ContinuousSpectrum(y90, "bm").process(raw_decay_rads_beta, raw_bins_multistate, no_cut_filter)
        # raw_bins_multistate a 30 lignes par p_energy
        print(result["bm_0"])
        print(raw_bins_multistate[raw_bins_multistate["p_energy"] == 0])
        assert len(result["bm_0"]) == 30
 
    def test_base_intensity_registered_in_filter(self, y90, raw_decay_rads_beta, raw_bins, no_cut_filter):
        ContinuousSpectrum(y90, "bm").process(raw_decay_rads_beta, raw_bins, no_cut_filter)
        # p_energy=0 → intensity_beta sum = 100.0 + 100.0 = 200.0
        assert no_cut_filter._base_intensity["bm"] == pytest.approx(200.0)
 
    def test_energy_cut_reduces_output(self, y90, raw_decay_rads_beta, raw_bins):
        f_no_cut   = __import__('gatetools.nuclear.filters', fromlist=['EmissionFilter']).EmissionFilter(e_cut=0.0)
        f_with_cut = __import__('gatetools.nuclear.filters', fromlist=['EmissionFilter']).EmissionFilter(e_cut=1.0)
        full = ContinuousSpectrum(y90, "bm").process(raw_decay_rads_beta, raw_bins, f_no_cut)
        cut  = ContinuousSpectrum(y90, "bm").process(raw_decay_rads_beta, raw_bins, f_with_cut)
        assert len(cut) <= len(full)
