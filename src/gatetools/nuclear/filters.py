 # src/nuclear/filters.py
from scipy.interpolate import InterpolatedUnivariateSpline
import pandas as pd
import numpy as np
import logging

from .models import EMISSION_TYPES, INTENSITY_KEY, ENERGY_KEY

logger = logging.getLogger(__name__)

class EmissionFilter:
    """
    Apply intensity / energy cuts to reduce simulation time.
    Stores per-type base & post-cut intensities for later normalisation.
    """

    def __init__(self, i_cut: float=0, e_cut: float=0):
        self._i_cut = i_cut
        self._e_cut = e_cut
        self._base_intensity = {key:0 for key in EMISSION_TYPES}
        self._cut_intensity = {key:0 for key in EMISSION_TYPES}
        self._e_max = {key:0 for key in EMISSION_TYPES}
        self._cut_factor: float | None = None
        self._emission_factor: float | None = None

    # ------------------------------------------------------------------
    # Cuts
    # ------------------------------------------------------------------

    def apply_cuts(self, part: str, df: pd.DataFrame, fields: str) -> pd.DataFrame:
        df = df[df[INTENSITY_KEY[fields]] > self._i_cut]
        df = df[df[ENERGY_KEY[fields]] > self._e_cut]
        return df

    # ------------------------------------------------------------------
    # Intensity bookkeeping
    # ------------------------------------------------------------------

    def set_base_intensity(self, df: pd.DataFrame, rad_type: str, *, beta_intensities: dict[float: float] | None = None) -> None:
        if beta_intensities is None:
            self._base_intensity[rad_type] = float(sum(df["intensity"]))
        else:
            self._base_intensity[rad_type] = list(beta_intensities.values())[0] if len(beta_intensities.keys()) == 1 else list(beta_intensities.values())

    def set_cut_intensity(self, df: pd.DataFrame, rad_type: str, *, beta_intensities: dict[float: float] | None = None) -> None:
        if beta_intensities is None:
            self._cut_intensity[rad_type] = sum(df["intensity"])
        else:
            splines=[InterpolatedUnivariateSpline(df["bin_en"][df["p_energy"] == p_energy].to_numpy(),
                                                                    df["dn_de"][df["p_energy"] == p_energy].to_numpy(),k=1)
                                    for p_energy in beta_intensities.keys()]
            e_cut = self._e_cut
            e_max = np.max(df["bin_en"])
            ratio = np.array([s.integral(e_cut,e_max) / s.integral(0,e_max) for s in splines])
            self._cut_intensity[rad_type] = ratio * self._base_intensity[rad_type]

    def compute_cut_factor(self) -> None:
        def _flatten_sum(x):
            s = 0
            for el in x:
                s += sum(el) if isinstance(el, list) else el
            return s
        self._emission_factor = _flatten_sum(self._base_intensity.values())/100   
        self._cut_factor = _flatten_sum(self._cut_intensity.values())/self._emission_factor/100 

#        logger.info("Cut factor: %s  (%s % of emission survives)", self._cut_factor, self._cut_factor * 100)