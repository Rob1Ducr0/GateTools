# src/nuclear/client.py
from curl_cffi import requests as curl_requests
from io import StringIO
import diskcache
import hashlib
import json
import pandas as pd
import logging
import platformdirs
import time 
import random

from .models import Nuclide, FIELDS_TYPE, EMISSION_TYPES

logger = logging.getLogger(__name__)

class IAEALivechartClient:
    """
    Client for the Nuclear Data Service (NDS) API
    """
    _BASE_URL = "https://nds.iaea.org/relnsd/v1/data"
    _DEFAULT_CACHE = platformdirs.user_cache_dir("gatetools/iaea")

    def __init__(self, cache_dir: str = _DEFAULT_CACHE):
        # Use most recent TLS fingerprint to bypass Error 403
        self._session = curl_requests.Session(impersonate="chrome124")  
        self._cache = diskcache.Cache(cache_dir)

    def query(self, nuclide : Nuclide, rad_type : str, fields : str) -> pd.DataFrame:
        """
        Fetch nuclear data from the NDS API (or from disk cache).

        Arguments:
            nuclide   : target nuclide
            rad_type  : one of EMISSION_TYPES
            fields    : one of FIELDS_TYPE
        """

        if fields not in FIELDS_TYPE:
            raise ValueError(f"Invalid fields: {fields} | Expected one of {FIELDS_TYPE}")
        if rad_type not in EMISSION_TYPES:
            raise ValueError(f"Invalid rad_types: {fields} | Expected one of {EMISSION_TYPES}")

        key = self._cache_key(nuclide, rad_type, fields)

        # Check cache if available
        if key in self._cache:
            logger.debug("Cache hit – %s %s %s", nuclide.nuclide_id, rad_type, fields)
            return pd.read_csv(StringIO(self._cache[key]))

        return self._fetch(nuclide, rad_type, fields, key)

    def clear_cache(self) -> None:
        self._cache.clear()
        logger.info("Cache cleared")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _cache_key(self, nuclide: Nuclide, rad_type: str, fields: str) -> str:
        payload = json.dumps({
            "nuclide": nuclide.nuclide_id,
            "metastable": nuclide.metastable,
            "rad_type": rad_type,
            "fields": fields
        }, sort_keys=True)
        return hashlib.md5(payload.encode()).hexdigest()

    def _fetch(self, nuclide: Nuclide, rad_type: str, fields: str, key: str) -> pd.DataFrame:
        params = {  "fields": fields, 
                    "nuclides": nuclide.nuclide_id, 
                    "rad_types":rad_type
        }
        if nuclide.metastable:
            params["metastable_seqno"] = nuclide.metastable

        logger.debug("Fetching %s    rad_type=%s  fields=%s", nuclide.label, rad_type, fields)

        for attempt in range(3):
            time.sleep(random.uniform(0.5, 1.5))
            r = self._session.get(self._BASE_URL, params=params, timeout=10)
            if r.status_code == 403:
                logger.warning("403 on attempt %d/3 for %s", attempt + 1, nuclide.label)
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()

            logger.info("Fetched and cached %s %s %s", nuclide.label, rad_type, fields)
            self._cache.set(key, r.text, expire=60*60*24*30) # Expired after 30 days
            
            return pd.read_csv(StringIO(r.text))

        logger.error("Persistent 403 for %s %s %s — giving up", nuclide.label, rad_type, fields)
        raise RuntimeError(f"persistent 403 for {nuclide.nuclide_id}, {rad_type}, {fields}")