"""
VaakShastra PM-KISAN — Beneficiary status check.

Reality: PM-KISAN has NO public API. Individual status requires OTP verification.

Approach:
  1. Best-effort web scraping of pmkisan.gov.in/BeneficiaryStatus.aspx
  2. If scraping fails (CAPTCHA, site changes): return honest "check manually" message

Caches results for 6 hours (payment status doesn't change frequently).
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


class PMKisanHandler(BaseTaskHandler):
    """
    PM-KISAN beneficiary status check via web scraping.

    WARNING: This is inherently fragile. The PM-KISAN portal is an ASP.NET
    WebForms app that may add CAPTCHAs or change HTML at any time.
    We handle failures gracefully with helpful manual-check instructions.
    """

    TASK_NAME = "pm_kisan"
    CACHE_TTL_SECONDS = 21600  # 6 hours

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=2, min=2, max=8),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def _scrape_beneficiary_status(
        self, aadhaar_last4: str = "", farmer_name: str = "", state: str = ""
    ) -> dict[str, Any] | None:
        """
        Attempt to scrape PM-KISAN beneficiary status.

        The portal requires either registration number or Aadhaar.
        Since we only have last 4 digits of Aadhaar (privacy), we try
        the "Know Your Status" page.
        """
        url = "https://pmkisan.gov.in/BeneficiaryStatus.aspx"

        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36",
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "hi,en;q=0.9",
            },
        ) as client:
            # Step 1: GET page for ViewState
            page = await client.get(url)
            if page.status_code != 200:
                logger.warning("PM-KISAN portal returned {}", page.status_code)
                return None

            soup = BeautifulSoup(page.text, "lxml")

            # Check for CAPTCHA
            captcha = soup.find("img", {"id": lambda x: x and "captcha" in x.lower()})
            if captcha:
                logger.warning("PM-KISAN portal has CAPTCHA — cannot automate")
                return None

            viewstate = soup.find("input", {"name": "__VIEWSTATE"})
            if not viewstate:
                logger.warning("PM-KISAN: Cannot extract ViewState")
                return None

            # The portal requires full Aadhaar or registration number + OTP
            # With only last 4 digits, we cannot query directly
            # Return a structured "manual check needed" result
            logger.info("PM-KISAN: Portal requires full auth (OTP). Returning guidance.")
            return None

    async def _execute(self, entities: dict[str, Any]) -> dict[str, Any]:
        """
        Execute PM-KISAN status check.

        Since the portal requires OTP verification, we provide:
        1. Attempt scraping (best effort)
        2. Helpful guidance on how to check manually
        """
        aadhaar_last4 = entities.get("aadhaar_last4", "")
        farmer_name = entities.get("farmer_name", "")
        state = entities.get("state", "")

        # Attempt scraping
        try:
            result = await self._scrape_beneficiary_status(
                aadhaar_last4=aadhaar_last4,
                farmer_name=farmer_name,
                state=state,
            )
            if result:
                return result
        except Exception as exc:
            logger.warning("PM-KISAN scraping failed: {}", exc)

        # Scraping failed or portal requires OTP — provide manual guidance
        # This is the honest, user-respecting approach
        guidance_parts = []

        if aadhaar_last4 and state:
            guidance_parts.append(
                f"Aapke Aadhaar ke aakhri 4 ank ({aadhaar_last4}) aur state ({state}) "
                f"ki jaankari mili hai."
            )

        guidance_parts.append(
            "PM Kisan ka status check karne ke liye aap do tarike apna sakte hain. "
            "Pehla, apne phone mein PM-KISAN app download karein aur Aadhaar se login karein. "
            "Doosra, nzdiki CSC center ya gram panchayat office mein jaake pata kar sakte hain."
        )

        if farmer_name:
            guidance_parts.append(
                f"Agar {farmer_name} ka naam sahi hai toh aapko jaldi jawaab mil jaayega."
            )

        return {
            "status": "guidance",
            "aadhaar_last4": aadhaar_last4,
            "farmer_name": farmer_name,
            "state": state,
            "last_payment_amount": None,
            "last_payment_date": None,
            "next_expected_date": None,
            "source": "pm_kisan_guidance",
            "human_readable_response": " ".join(guidance_parts),
        }
