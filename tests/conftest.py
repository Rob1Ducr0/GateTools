import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock

from gatetools.nuclear import Nuclide, EmissionFilter, IAEALivechartClient

# -----------------------------
# Fixtures: nuclides
# -----------------------------

@pytest.fixture
def y90():
    """Y90: mainly beta emission"""
    return Nuclide(name="y", A=90)

@pytest.fixture
def y90m():
    """Y90 metastable"""
    return Nuclide(name="y", A=90, metastable=1)

@pytest.fixture
def tc99m1():
    """Isomer Tc99: tests for metastable case"""
    return Nuclide(name="tc", A=99, metastable=1)

# ------------------------------
# Fixtures: filters
# ------------------------------

@pytest.fixture
def no_cut_filter():
    return EmissionFilter()

@pytest.fixture
def energy_cut_filter():
    return EmissionFilter(e_cut=1.5, i_cut=0)

@pytest.fixture
def intensity_cut_filter():
    return EmissionFilter(e_cut=0, i_cut=1)

@pytest.fixture
def cut_all_filter():
    return EmissionFilter(e_cut=10, i_cut=1000)

# --------------------------
# Fixtures: Dummy dataframe
# --------------------------

# Discrete Emission
@pytest.fixture
def raw_discrete():
    """ Dummy discrete emission from Y90 fundamental state to Zr90 """
    return pd.DataFrame({
        "energy":    [100.0, 200.0, 300.0],
        "intensity": [ 80.0,  15.0,   5.0],
        "d_z":       [   40,    40,    40],
        "d_n":       [   50,    50,    50],
        "d_symbol":  [ "Zr",  "Zr",  "Zr"],
        "p_z":       [   39,    39,    39],
        "p_n":       [   51,    51,    51],
        "p_symbol":  [  "Y",    "Y",  "Y"],
        "p_energy":  [    0,     0,     0],
    })

@pytest.fixture
def raw_discrete_with_excited():
    """ Dummy discrete emission from Y90 to Zr90 including Y90 excited state emission"""
    return pd.DataFrame({
        "energy":    [100.0, 200.0, 300.0],
        "intensity": [ 80.0,  15.0,   5.0],
        "d_z":       [   39,    40,    40],
        "d_n":       [   51,    50,    50],
        "d_symbol":  [  "Y",  "Zr",  "Zr"],
        "p_z":       [   39,    39,    39],
        "p_n":       [   51,    51,    51],
        "p_symbol":  [  "Y",    "Y",  "Y"],
        "p_energy":  [    0,     0,     0],
    })

@pytest.fixture
def raw_discrete_with_null():
    """ Dummy discrete emission from Y90 to Zr90 including null values"""
    return pd.DataFrame({
        "energy":    [100.0, 200.0, 300.0],
        "intensity": [ 80.0,  None,  None],
        "d_z":       [   40,    40,    40],
        "d_n":       [   50,    50,    50],
        "d_symbol":  [ "Zr",  "Zr",  "Zr"],
        "p_z":       [   39,    39,    39],
        "p_n":       [   51,    51,    51],
        "p_symbol":  [  "Y",    "Y",  "Y"],
        "p_energy":  [    0,     0,     0],
    })

#Continuous Emission
@pytest.fixture
def raw_decay_rads_beta():
    """
    decay_rads for beta emission
    Two beta transitions from p_energy=0, one from p_energy=682 keV.
    """
    return pd.DataFrame({
        "p_energy":       [  0.0,   0.0,  682.01],
        "intensity_beta": [100.0, 100.0,   0.0018],
    })

@pytest.fixture
def raw_bins():
    """
    Dummy bin_beta from 0 to 2 MeV
    All emissions from p_energy = 0
    """
    energies = np.linspace(0, 2000, 50)
    dn_de    = np.maximum(0.0, 1.0 - energies / 2000.0)
    return pd.DataFrame({
        "bin_en":    energies,
        "dn_de":     dn_de,
        "p_energy":  0,
        "d_z":       40,
        "d_n":       50,
        "d_symbol":  "Zr",
        "p_z":       39,
        "p_n":       51,
        "p_symbol":  "Y",
    })

@pytest.fixture
def raw_bins_multistate():
    """
    Dummy bin_beta with two p_energy (for metastable nuclides)
    """
    energies = np.linspace(0.1, 2000, 30)
    dn_de    = np.maximum(0.1, 1.0 - energies / 2000.0)
    df_0   = pd.DataFrame({
        "bin_en": energies, 
        "dn_de": dn_de,       
        "p_energy": 0.0,
        "d_z":       40,
        "d_n":       50,
        "d_symbol":  "Zr",
        "p_z":       39,
        "p_n":       51,
        "p_symbol":  "Y",
        })
    df_682 = pd.DataFrame({
        "bin_en": energies, 
        "dn_de": dn_de * 0.5, 
        "p_energy": 682.0,
        "d_z":       40,
        "d_n":       50,
        "d_symbol":  "Zr",
        "p_z":       39,
        "p_n":       51,
        "p_symbol":  "Y",
        })

    return pd.concat([df_0, df_682], ignore_index=True)


# --------------------------
# Fixtures: mock client
# --------------------------

@pytest.fixture
def mock_client(raw_discrete, raw_decay_rads_beta, raw_bins):
    """
    IAEALivechartClient mocké - aucun appek réseau.
    Retourne des DataFrames synthétiques selon (rad_type, fields)
    """

    client = MagicMock(spec=IAEALivechartClient)

    def _side_effect(nuclide, rad_type, fields):
        if fields == "bin_beta":
            return raw_bins
        if fields == "decay_rads" and rad_type in ("bm", "bp"):
            return raw_decay_rads_beta
        return raw_discrete

    client.query.side_effect = _side_effect
    return client