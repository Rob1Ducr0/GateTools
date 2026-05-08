 # src/nuclear/spectra.py
import pandas as pd
import logging

from .models import Nuclide, KEV_TO_MEV
from .filters import EmissionFilter

logger = logging.getLogger(__name__)

class DiscreteSpectrum:
    """
    Process discrete-emission data (gamma, electron, alpha, X-ray).
    Receives a pre-fetched raw DataFrame
    """
    def __init__(self, nuclide : Nuclide = None, rad_type: str = None):
        self._nuclide = nuclide
        self._rad_type = rad_type

    def process(self, raw:pd.DataFrame, emission_filter: EmissionFilter) -> pd.DataFrame:
        if raw.empty:
            # no emission of part in the decay scheme
            logger.debug("No %s emission for %s", self._rad_type, self._nuclide.label)
            return raw

        df = raw.copy()
        # Clean null data if present in database
        df = df[df["intensity"].notnull() & df["energy"].notnull()]

        # If not metastable source, do not take emission from excited states
        if not self._nuclide.metastable:   
            n_before = len(df)             
            df = self._reduce_to_fundamental_state(df)
            logger.debug("Dropped %d excited-state rows for %s", n_before - len(df), self._nuclide.label)

        df = df[["energy", "intensity"]]
        df["energy"] *= KEV_TO_MEV

        emission_filter.set_base_intensity(df=df, rad_type=self._rad_type)
        df = emission_filter.apply_cuts(part=self._rad_type, df=df, fields="decay_rads")
        emission_filter.set_cut_intensity(df=df, rad_type=self._rad_type)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reduce_to_fundamental_state(self, df:pd.DataFrame) -> None:
        # Find mother as actual nuclide
        df["p_A"] = df[["p_z","p_n"]].sum(axis=1)
        df = df[(df["p_energy"] == 0) & 
                    (df["p_symbol"] == self._nuclide.name.capitalize()) &
                    (df["p_A"] == self._nuclide.A)
                    ]
        # Find daughter =/= from mother (since supposed in fundamental state)
        df["d_A"] = df[["d_z","d_n"]].sum(axis=1)
        df = df[~(
                    (df["d_A"] == self._nuclide.A) & 
                    (df["d_symbol"] == self._nuclide.name.capitalize())
                )]
        return df

class ContinuousSpectrum:
    """
    Process continuous-emission data (beta spectra).
    Receives two pre-fetched DataFrames; does not call the HTTP client.
    """
    def __init__(self, nuclide : Nuclide = None, rad_type: str = None):
        self._nuclide = nuclide
        self._rad_type = rad_type

    def process(self, raw_decay:pd.DataFrame, raw_bins:pd.DataFrame, emission_filter: EmissionFilter) -> dict[str, pd.DataFrame]:
        """
        Clean, filter, and normalise beta-spectrum DataFrames.
 
        Parameters
        ----------
        raw_decay      : 'decay_rads' DataFrame (beta intensities per p_energy)
        raw_bins       : 'bin_beta'   DataFrame (spectral shape)
        emission_filter: filter instance (updated in-place with intensity stats)
        """
        if raw_decay.empty:
            # no emission of beta in the decay scheme
            return {self._rad_type: raw_decay}

        beta_intensities = self._extract_beta_intensities(raw_decay=raw_decay)
        logger.debug("%s beta intensities by p_energy: %s", self._rad_type, beta_intensities)
#        p_energies = sorted(raw_decay["p_energy"].unique().tolist())
        logger.debug("%s p_energies", beta_intensities.keys())
        df = raw_bins.copy()
        if not self._nuclide.metastable:
#            logger.debug(self._nuclide.metastable)
            # Only the fundamental state
            df = self._reduce_to_fundamental_state(df)
            beta_intensities = {0: beta_intensities[0]}



        df = df[["bin_en", "dn_de", "p_energy"]] 
        df["bin_en"] *= KEV_TO_MEV

        # For continuous spectrum, cut_intensity is 
        emission_filter.set_base_intensity(df=df, rad_type=self._rad_type, beta_intensities=beta_intensities)
        emission_filter.set_cut_intensity(df=df, rad_type=self._rad_type, beta_intensities=beta_intensities)
        df_p_energy = {self._rad_type+"_"+str(p_energy): df[df["p_energy"] == p_energy] for p_energy in beta_intensities.keys()}
        for p_energy in beta_intensities.keys():
            df_p_energy[self._rad_type+"_"+str(p_energy)] = df[["bin_en", "dn_de"]] 
            df_p_energy[self._rad_type+"_"+str(p_energy)] = emission_filter.apply_cuts(part=self._rad_type, df=df_p_energy[self._rad_type+"_"+str(p_energy)], fields="bin_beta")
        return df_p_energy

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reduce_to_fundamental_state(self, df) -> pd.DataFrame:
        # Find mother as actual nuclide
        df["p_A"] = df[["p_z","p_n"]].sum(axis=1)
        df = df[(df["p_energy"] == 0) & 
                    (df["p_symbol"] == self._nuclide.name.capitalize()) &
                    (df["p_A"] == self._nuclide.A)
                    ]
        # Find daughter =/= from mother (since supposed in fundamental state)
        df["d_A"] = df[["d_z","d_n"]].sum(axis=1)
        df = df[~(
                    (df["d_A"] == self._nuclide.A) & 
                    (df["d_symbol"] == self._nuclide.name.capitalize())
                )]
        return df

    def _extract_beta_intensities(self, raw_decay: pd.DataFrame)-> dict[float, float]:
        """
        In order to compute integral ratio, we need the intensities for each beta decay
        Return as a dict {p_energy: intensity}
        """
        return (
            raw_decay
            .groupby("p_energy")["intensity_beta"]
            .sum()
            .sort_index()
            .to_dict()
        )