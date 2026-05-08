# src/nuclear/models.py
from dataclasses import dataclass

FIELDS_TYPE = ["bin_beta", "decay_rads"]
INTENSITY_KEY = {"bin_beta" : "dn_de",
                "decay_rads" : "intensity"}
ENERGY_KEY = {"bin_beta" : "bin_en",
                "decay_rads" : "energy"}
EMISSION_TYPES = ["bm", "bp", "e", "g", "a", "x"] # (bm:beta-, bp:beta+, e:electron, g:gamma, a:alpha, x:x-ray)
DISCRETE_EMISSION = ["e", "g", "a", "x"]
CONTINUOUS_EMISSION = ["bm", "bp"]
KEV_TO_MEV = 1e-3

@dataclass
class Nuclide:
    name: str
    A: int
    metastable: int = 0

    @property
    def nuclide_id(self) -> str:
        """ Format used for NDS API : '64cu', '90y', ... """
        return f"{self.A}{self.name.lower()}"

    @property
    def label(self) -> str:
        """ Generic Format : 'Cu64', 'Y90', ... """
        suffix = f"m{self.metastable}" if self.metastable else ""
        return f"{self.name.capitalize()}{self.A}{suffix}"