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
        results = service.get_all_emissions(y90, emission_filter=no_cut_filter)
        assert set(results.keys()) == set(EMISSION_TYPES)