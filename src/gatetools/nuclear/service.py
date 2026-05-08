 # src/nuclear/service.py
import pandas as pd
import logging

from .models import Nuclide, EMISSION_TYPES, DISCRETE_EMISSION, CONTINUOUS_EMISSION
from .filters import EmissionFilter
from .client import IAEALivechartClient
from .spectra import DiscreteSpectrum, ContinuousSpectrum

logger = logging.getLogger(__name__)

class NuclearDataService:
    """
    High-level orchestrator: fetches raw data via IAEALivechartClient,
    delegates processing to Spectrum classes, and applies EmissionFilter.
 
    Dependency graph :
        NuclearDataService
            ├── IAEALivechartClient   (HTTP only)
            ├── DiscreteSpectrum      (processing only)
            ├── ContinuousSpectrum    (processing only)
            └── EmissionFilter        (cuts + normalisation)
    """
    def __init__(self, client:IAEALivechartClient):
        self._client = client

    def get_all_emissions(self, nuclide: Nuclide, *, emission_filter: EmissionFilter | None = None) -> dict[str, pd.DataFrame]:
        """
        Return a dict mapping each emission type to its processed DataFrame.
 
        Parameters
        ----------
        nuclide         : target nuclide
        emission_filter : optional filter; defaults to no cuts
        """

        if emission_filter is None: 
            emission_filter = EmissionFilter()

        results: dict[str, pd.DataFrame] = {} 

        logger.info("Starting emission extraction for %s", nuclide.label)

        for rad_type in EMISSION_TYPES:
            if rad_type in DISCRETE_EMISSION:
                logger.debug("Processing discrete emission: %s", rad_type)
                raw = self._client.query(nuclide=nuclide, rad_type=rad_type, fields="decay_rads")
                processor = DiscreteSpectrum(nuclide=nuclide, rad_type=rad_type)
                results[rad_type] = processor.process(raw=raw, emission_filter=emission_filter)

            elif rad_type in CONTINUOUS_EMISSION:
                logger.debug("Processing continuous emission: %s", rad_type)
                raw_decay = self._client.query(nuclide=nuclide, rad_type=rad_type, fields="decay_rads")
                raw_bins = self._client.query(nuclide=nuclide, rad_type=rad_type, fields="bin_beta")
                processor = ContinuousSpectrum(nuclide=nuclide, rad_type=rad_type)
                # For continuous (beta) emissions, if metastable, several beta spectrum can be associated and so, return a dict instead of a pd.DataFrame
                results = results | processor.process(raw_decay=raw_decay, raw_bins=raw_bins, emission_filter=emission_filter)

        emission_filter.compute_cut_factor()

#        logger.info("Done – %s | emission_factor=%.4f | cut_factor=%.4f", nuclide.label, emission_filter._emission_factor, emission_filter._cut_factor)
        return results