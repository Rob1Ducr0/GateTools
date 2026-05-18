"""
tests/unit/nuclear/test_service.py
=================================
Unitary tests for NuclearDataService

HTTP Client mocked from mock_client fixture
"""

import pytest
from gatetools.nuclear import NuclearDataService, EmissionFilter
from gatetools.nuclear.models import EMISSION_TYPES, DISCRETE_EMISSION, CONTINUOUS_EMISSION

class TestGetAllEmissions:

    def test_returns_all_emission_type_keys(self, y90, mock_client, no_cut_filter):
        service = NuclearDataService(mock_client)
        results = service.get_all_emissions(y90)
        filter = lambda x: x.split("_")[0] if (("bm" in x) or ("bp" in x)) else x
        emission = set([filter(r) for r in list(results.keys())])
        assert emission == set(EMISSION_TYPES)
    
    def test_discrete_types_trigger_one_query_each(self, y90, mock_client, no_cut_filter):
        """
        Chaque type discret (e, g, a, x) doit déclencher exactement
        1 appel query avec fields='decay_rads'.
        """
        service = NuclearDataService(mock_client)
        service.get_all_emissions(y90, emission_filter=no_cut_filter)
 
        discrete_calls = [
            c for c in mock_client.query.call_args_list
            if c.kwargs.get("fields") == "decay_rads"
            and c.kwargs.get("rad_type") in DISCRETE_EMISSION
        ]
        assert len(discrete_calls) == len(DISCRETE_EMISSION)

    def test_continuous_types_trigger_two_queries_each(self, y90, mock_client, no_cut_filter):
        """
        Chaque type continu (bm, bp) doit déclencher 2 appels :
        un pour decay_rads, un pour bin_beta.
        """
        service = NuclearDataService(mock_client)
        service.get_all_emissions(y90, emission_filter=no_cut_filter)
 
        beta_calls = [
            c for c in mock_client.query.call_args_list
            if c.kwargs.get("rad_type") in CONTINUOUS_EMISSION
        ]
        assert len(beta_calls) == len(CONTINUOUS_EMISSION) * 2
 
    def test_compute_cut_factor_called_after_all_emissions(self, y90, mock_client):
        """cut_factor doit être défini après get_all_emissions."""
        f = EmissionFilter()
        NuclearDataService(mock_client).get_all_emissions(y90, emission_filter=f)
        assert f._cut_factor is not None

    def test_default_filter_created_when_none_passed(self, y90, mock_client):
        """Passer emission_filter=None ne doit pas lever d'exception."""
        service = NuclearDataService(mock_client)
        results = service.get_all_emissions(y90)
        assert results is not None
 
    def test_nuclide_passed_to_client_queries(self, y90, mock_client, no_cut_filter):
        """Le bon nucléide doit être passé à chaque appel client."""
        service = NuclearDataService(mock_client)
        service.get_all_emissions(y90, emission_filter=no_cut_filter)
 
        for call in mock_client.query.call_args_list:
            assert call.kwargs.get("nuclide") == y90