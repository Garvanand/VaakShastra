"""
VaakShastra Ration Card — PDS status check (Maharashtra focus).

Primary:  Maharashtra PDS portal (rcms.mahafood.gov.in)
Fallback: NFSA portal (nfsa.gov.in)

Caches results for 1 hour.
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

from vaakshastra.tasks.base import BaseTaskHandler


class RationCardHandler(BaseTaskHandler):
    """
    Ration card / PDS status check.

    Focused on Maharashtra (MVP state). Extendable to other states.
    """

    TASK_NAME = "ration_card"
    CACHE_TTL_SECONDS = 3600  # 1 hour

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=2, min=2, max=8),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def _query_maharashtra_pds(
        self,
        ration_card_number: str = "",
        phone_number: str = "",
        district: str = "",
    ) -> dict[str, Any] | None:
        """
        Query Maharashtra PDS portal (rcms.mahafood.gov.in).

        This portal may require specific form interactions.
        """
        base_url = "https://rcms.mahafood.gov.in"

        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36",
                "Accept-Language": "hi,mr;q=0.9,en;q=0.8",
            },
        ) as client:
            try:
                # Try the public search endpoint
                search_url = f"{base_url}/PublicDistribution/SearchRationCard"

                page = await client.get(search_url)
                if page.status_code != 200:
                    logger.warning("Maharashtra PDS portal returned {}", page.status_code)
                    return None

                soup = BeautifulSoup(page.text, "lxml")

                # Check if we can find a search form
                form = soup.find("form")
                if not form:
                    logger.warning("Maharashtra PDS: No search form found")
                    return None

                # The portal typically requires ration card number
                if not ration_card_number:
                    return None

                # Attempt form submission
                # Note: Actual form fields vary by portal version
                viewstate = soup.find("input", {"name": "__RequestVerificationToken"})
                form_data = {}
                if viewstate:
                    form_data["__RequestVerificationToken"] = viewstate.get("value", "")
                form_data["RationCardNo"] = ration_card_number
                if district:
                    form_data["District"] = district

                resp = await client.post(search_url, data=form_data)
                if resp.status_code != 200:
                    return None

                result_soup = BeautifulSoup(resp.text, "lxml")

                # Try to parse result table
                table = result_soup.find("table", class_="table")
                if table:
                    rows = table.find_all("tr")
                    if len(rows) >= 2:
                        cells = rows[1].find_all("td")
                        if len(cells) >= 4:
                            return {
                                "holder_name": cells[0].get_text(strip=True),
                                "card_type": cells[1].get_text(strip=True),
                                "members": cells[2].get_text(strip=True),
                                "district": cells[3].get_text(strip=True) if len(cells) > 3 else district,
                            }

            except Exception as exc:
                logger.warning("Maharashtra PDS query failed: {}", exc)

        return None

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=2, min=2, max=5),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def _query_nfsa_portal(
        self,
        ration_card_number: str = "",
        state: str = "Maharashtra",
    ) -> dict[str, Any] | None:
        """
        Fallback: Query National Food Security Act (NFSA) portal.
        """
        url = "https://nfsa.gov.in/public/FPS_TransactionDetails.aspx"

        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36",
            },
        ) as client:
            try:
                page = await client.get(url)
                if page.status_code == 200:
                    soup = BeautifulSoup(page.text, "lxml")
                    # NFSA portal parsing logic
                    # Structure varies; best-effort extraction
                    logger.info("NFSA portal accessed, parsing not yet reliable")
            except Exception as exc:
                logger.warning("NFSA portal failed: {}", exc)

        return None

    async def _execute(self, entities: dict[str, Any]) -> dict[str, Any]:
        """
        Execute ration card status check with fallback chain.
        """
        ration_card_number = entities.get("ration_card_number", "")
        phone_number = entities.get("phone_number", "")
        district = entities.get("district", "")

        # Try Maharashtra PDS first
        if ration_card_number:
            try:
                result = await self._query_maharashtra_pds(
                    ration_card_number=ration_card_number,
                    phone_number=phone_number,
                    district=district,
                )
                if result:
                    return self._format_result(result, district)
            except Exception as exc:
                logger.warning("Maharashtra PDS failed: {}", exc)

            # Try NFSA fallback
            try:
                result = await self._query_nfsa_portal(
                    ration_card_number=ration_card_number,
                )
                if result:
                    return self._format_result(result, district)
            except Exception as exc:
                logger.warning("NFSA portal failed: {}", exc)

        # All sources failed or insufficient input
        if not ration_card_number and not phone_number:
            human_response = (
                "Ration card ki jaankari ke liye aapka ration card number "
                "ya registered mobile number chahiye. Kripya bataiye."
            )
            return {
                "status": "needs_input",
                "human_readable_response": human_response,
            }

        return {
            "status": "guidance",
            "human_readable_response": (
                "Ration card ki jaankari abhi online uplabdh nahi ho paayi. "
                "Aap apne nzdiki ration dukaan ya tehsil office mein "
                "jaake pata kar sakte hain. "
                f"{'Aapka district ' + district + ' hai. ' if district else ''}"
                "Ration card number aur Aadhaar card saath le jaayein."
            ),
            "source": "ration_guidance",
        }

    def _format_result(
        self, raw: dict[str, Any], district: str
    ) -> dict[str, Any]:
        """Format raw result into standardised response."""
        card_type = raw.get("card_type", "")
        holder_name = raw.get("holder_name", "")
        members = raw.get("members", "")

        # Card type explanation
        type_explanation = {
            "AAY": "Antyodaya Anna Yojana — sabse kam daam mein rashan milta hai",
            "BPL": "BPL category — riayati dar mein rashan milta hai",
            "APL": "APL category",
            "PHH": "Priority Household — Garib parivaar",
        }

        type_info = type_explanation.get(card_type.upper(), card_type)

        # Entitlement info based on card type
        entitlements = {
            "AAY": "35 kg anaj prati mahina 1-3 rupaye per kg",
            "BPL": "25 kg anaj prati mahina riayati dar mein",
            "PHH": "5 kg anaj prati vyakti prati mahina",
            "APL": "Bazaar dar mein anaj uplabdh",
        }
        entitlement = entitlements.get(card_type.upper(), "")

        human_response = f"Aapka ration card {card_type} category ka hai."
        if holder_name:
            human_response += f" Card dhaarak: {holder_name}."
        if members:
            human_response += f" Parivaar mein {members} sadasya hain."
        if entitlement:
            human_response += f" Aapko {entitlement} milta hai."

        return {
            "status": "success",
            "holder_name": holder_name,
            "card_type": card_type,
            "card_type_explanation": type_info,
            "members": members,
            "district": district,
            "entitlement": entitlement,
            "source": "maharashtra_pds",
            "human_readable_response": human_response,
        }
