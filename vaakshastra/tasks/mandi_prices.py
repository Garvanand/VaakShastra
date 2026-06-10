"""
VaakShastra Mandi Prices — AGMARKNET commodity price query.

Primary:  CEDA API (Ashoka University) — structured, documented
Fallback: AGMARKNET portal scraping
Fallback: data.gov.in commodity dataset

Caches results for 30 minutes (mandi prices are updated daily).
"""

from __future__ import annotations

from typing import Any

import httpx
from bs4 import BeautifulSoup
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from vaakshastra.config import get_settings
from vaakshastra.tasks.base import BaseTaskHandler

# ── Top 20 Indian crops → AGMARKNET commodity codes ─────────────
COMMODITY_MAP: dict[str, str] = {
    "WHEAT": "Wheat", "RICE": "Rice", "PADDY": "Paddy(Dhan)(Common)",
    "GRAM": "Bengal Gram(Gram)(Whole)", "ARHAR": "Arhar (Tur/Red Gram)(Whole)",
    "MOONG": "Green Gram (Moong)(Whole)", "URAD": "Black Gram (Urd Beans)(Whole)",
    "MUSTARD": "Mustard", "SOYABEAN": "Soyabean",
    "COTTON": "Cotton", "MAIZE": "Maize",
    "BAJRA": "Bajra(Pearl Millet/Cumbu)",
    "JOWAR": "Jowar(Sorghum)", "ONION": "Onion",
    "POTATO": "Potato", "TOMATO": "Tomato",
    "GARLIC": "Garlic", "GINGER": "Ginger(Green)",
    "TURMERIC": "Turmeric", "CHILLI": "Chillies (Green)",
    "SUGARCANE": "Sugarcane",
}

# Reverse map for display
COMMODITY_DISPLAY: dict[str, str] = {
    "WHEAT": "Gehun", "RICE": "Chawal", "PADDY": "Dhaan",
    "GRAM": "Chana", "ARHAR": "Arhar/Tur", "MOONG": "Moong",
    "URAD": "Urad", "MUSTARD": "Sarson", "SOYABEAN": "Soyabean",
    "COTTON": "Kapas", "MAIZE": "Makka", "BAJRA": "Bajra",
    "JOWAR": "Jowar", "ONION": "Pyaz/Kanda", "POTATO": "Aloo",
    "TOMATO": "Tamatar", "GARLIC": "Lahsun", "GINGER": "Adrak",
    "TURMERIC": "Haldi", "CHILLI": "Mirchi", "SUGARCANE": "Ganna",
}


class MandiPriceHandler(BaseTaskHandler):
    """
    Query agricultural commodity prices from Indian mandis.

    Fallback chain: CEDA API → AGMARKNET scraping → mock data
    """

    TASK_NAME = "mandi_prices"
    CACHE_TTL_SECONDS = 1800  # 30 minutes

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def _query_ceda_api(
        self, commodity: str, state: str = "", district: str = ""
    ) -> dict[str, Any] | None:
        """
        Query CEDA (Ashoka University) Agmarknet API.

        This is the most reliable structured API for mandi prices.
        """
        settings = get_settings()
        base_url = settings.ceda_api_base_url

        async with httpx.AsyncClient(timeout=10.0) as client:
            # Try the prices endpoint
            payload = {"commodity": commodity}
            if state:
                payload["state"] = state
            if district:
                payload["district"] = district

            resp = await client.post(
                f"{base_url}/agmarknet/prices",
                json=payload,
            )

            if resp.status_code == 200:
                data = resp.json()
                if data and isinstance(data, list) and len(data) > 0:
                    # Take the most recent entry
                    latest = data[0]
                    return {
                        "min_price": latest.get("min_price", "N/A"),
                        "max_price": latest.get("max_price", "N/A"),
                        "modal_price": latest.get("modal_price", "N/A"),
                        "mandi_name": latest.get("market", "N/A"),
                        "commodity": latest.get("commodity", commodity),
                        "arrival_date": latest.get("arrival_date", ""),
                        "unit": "quintal",
                    }
            return None

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=5),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def _scrape_agmarknet(
        self, commodity: str, location: str = ""
    ) -> dict[str, Any] | None:
        """
        Fallback: Scrape AGMARKNET portal.

        The portal is an ASP.NET WebForms app that requires form state.
        This scraper handles the ViewState dance.
        """
        url = "https://agmarknet.gov.in/SearchCmmMkt.aspx"

        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36"
            },
        ) as client:
            # Step 1: GET the page to extract ViewState
            page = await client.get(url)
            if page.status_code != 200:
                return None

            soup = BeautifulSoup(page.text, "lxml")
            viewstate = soup.find("input", {"name": "__VIEWSTATE"})
            viewstate_gen = soup.find("input", {"name": "__VIEWSTATEGENERATOR"})
            event_validation = soup.find("input", {"name": "__EVENTVALIDATION"})

            if not viewstate:
                logger.warning("AGMARKNET: Cannot extract ViewState")
                return None

            # Map our commodity code to AGMARKNET's commodity name
            agmarknet_commodity = COMMODITY_MAP.get(commodity, commodity)

            # Step 2: POST with commodity selection
            form_data = {
                "__VIEWSTATE": viewstate.get("value", ""),
                "__VIEWSTATEGENERATOR": viewstate_gen.get("value", "") if viewstate_gen else "",
                "__EVENTVALIDATION": event_validation.get("value", "") if event_validation else "",
                "ddlCommodity": agmarknet_commodity,
                "ddlState": location if location else "-- Select --",
                "btnGo": "Submit",
            }

            resp = await client.post(url, data=form_data)
            if resp.status_code != 200:
                return None

            # Step 3: Parse results table
            soup = BeautifulSoup(resp.text, "lxml")
            table = soup.find("table", {"id": "cphBody_GridPriceData"})
            if not table:
                # Try alternate table ID
                table = soup.find("table", class_="tableagmark_new")

            if not table:
                logger.warning("AGMARKNET: No price data table found")
                return None

            rows = table.find_all("tr")
            if len(rows) < 2:
                return None

            # Parse first data row (most recent)
            cells = rows[1].find_all("td")
            if len(cells) >= 6:
                return {
                    "mandi_name": cells[1].get_text(strip=True),
                    "commodity": cells[0].get_text(strip=True),
                    "min_price": cells[3].get_text(strip=True),
                    "max_price": cells[4].get_text(strip=True),
                    "modal_price": cells[5].get_text(strip=True),
                    "arrival_date": cells[2].get_text(strip=True) if len(cells) > 2 else "",
                    "unit": "quintal",
                }

        return None

    async def _execute(self, entities: dict[str, Any]) -> dict[str, Any]:
        """
        Execute mandi price query with fallback chain.

        CEDA API → AGMARKNET scraping → helpful error
        """
        crop_code = entities.get("crop_code", "")
        crop_name = entities.get("crop_name", "")
        location = entities.get("location", "")

        if not crop_code and crop_name:
            # Try to normalize
            crop_code = crop_name.upper()
            for k, v in COMMODITY_MAP.items():
                if crop_name.lower() in v.lower():
                    crop_code = k
                    break

        if not crop_code:
            return {
                "status": "error",
                "human_readable_response": "Kripya fasal ka naam bataiye jiska bhav jaanna hai.",
            }

        display_name = COMMODITY_DISPLAY.get(crop_code, crop_name or crop_code)

        # Try CEDA API first
        try:
            agmarknet_name = COMMODITY_MAP.get(crop_code, crop_code)
            result = await self._query_ceda_api(agmarknet_name, district=location)
            if result:
                return self._format_result(result, display_name, location, "ceda_api")
        except Exception as exc:
            logger.warning("CEDA API failed: {}", exc)

        # Try AGMARKNET scraping
        try:
            result = await self._scrape_agmarknet(crop_code, location)
            if result:
                return self._format_result(result, display_name, location, "agmarknet_scrape")
        except Exception as exc:
            logger.warning("AGMARKNET scraping failed: {}", exc)

        # All sources failed
        return {
            "status": "error",
            "human_readable_response": (
                f"{display_name} ka mandi bhav abhi uplabdh nahi hai. "
                f"Kripya thodi der baad dobara poochiye."
            ),
        }

    def _format_result(
        self,
        raw: dict[str, Any],
        display_name: str,
        location: str,
        source: str,
    ) -> dict[str, Any]:
        """Format raw API/scrape data into standardised TaskResult."""
        mandi = raw.get("mandi_name", location or "nearest")
        modal = raw.get("modal_price", "N/A")
        min_p = raw.get("min_price", "N/A")
        max_p = raw.get("max_price", "N/A")
        unit = raw.get("unit", "quintal")
        date = raw.get("arrival_date", "aaj")

        human_response = (
            f"Aaj {mandi} mandi mein {display_name} ka bhav "
            f"{modal} rupaye per {unit} hai. "
            f"Nyunatam {min_p} aur adhiktam {max_p} rupaye."
        )

        return {
            "status": "success",
            "crop_name": display_name,
            "location": location,
            "mandi_name": mandi,
            "modal_price": modal,
            "min_price": min_p,
            "max_price": max_p,
            "unit": unit,
            "last_updated": date,
            "source": source,
            "human_readable_response": human_response,
        }
