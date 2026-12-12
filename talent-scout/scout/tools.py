"""The jobs API as a LangChain tool. Never raises: failures come back as text so the agent can adapt."""
import os
import time
import requests
from langchain_core.tools import tool

COUNTRIES = {"gb", "us", "in", "au", "ca", "de", "fr", "nl", "nz", "sg", "za", "br", "it", "pl", "es", "at", "ch", "mx"}
CURRENCY = {"us": "USD", "gb": "GBP", "in": "INR", "au": "AUD", "ca": "CAD", "de": "EUR", "fr": "EUR", "nl": "EUR",
            "nz": "NZD", "sg": "SGD", "za": "ZAR", "br": "BRL", "it": "EUR", "pl": "PLN", "es": "EUR", "at": "EUR",
            "ch": "CHF", "mx": "MXN"}


def _get(url: str, params: dict, tries: int = 3):
    """GET with timeout + exponential backoff on 429/5xx/timeouts."""
    last = "unknown error"
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 200:
                return r.json(), None
            last = f"HTTP {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break  # auth/bad request: retrying won't help
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(2 ** i)
    return None, last


def _compact(r: dict, country: str) -> dict:
    return {
        "id": str(r.get("id")),
        "title": r.get("title", ""),
        "company": (r.get("company") or {}).get("display_name", "Unknown"),
        "location": (r.get("location") or {}).get("display_name", ""),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",  # Adzuna's guess, not employer-disclosed
        "created": r.get("created", ""),
        "url": r.get("redirect_url", ""),
        "snippet": (r.get("description") or "")[:600],
        "country": country,
    }


@tool(response_format="content_and_artifact")
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30, pages: int = 2):
    """Search live job postings on Adzuna.

    Args:
        what: job title / keywords, e.g. "data analyst".
        where: location text, e.g. "Bangalore" or "Texas". Use "" to search the whole country.
        country: lowercase 2-letter country code (us, gb, in, au, ca, de, ...).
        max_days_old: only postings newer than this many days.
        pages: result pages to pull (50 postings per page, max 6).
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return "ERROR: ADZUNA_APP_ID / ADZUNA_APP_KEY not set.", []
    if country not in COUNTRIES:
        return f"ERROR: unsupported country '{country}'. Use one of {sorted(COUNTRIES)}.", []

    out, total, err = [], None, None
    for page in range(1, min(max(pages, 1), 6) + 1):
        data, err = _get(
            f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}",
            {"app_id": app_id, "app_key": app_key, "results_per_page": 50, "what": what,
             "where": where, "max_days_old": max_days_old, "content-type": "application/json"},
        )
        if data is None:
            break
        total = data.get("count", total)
        rows = data.get("results", [])
        out += [_compact(r, country) for r in rows]
        if len(rows) < 50:
            break
        time.sleep(0.3)

    if not out and err:
        return f"ERROR: jobs API failed ({err}) for '{what}' in '{where}'.", []
    sample = "; ".join(p["title"] for p in out[:4])
    return (f"Fetched {len(out)} postings for '{what}' in '{where or country}' (API reports {total} total)"
            + (f", partial because of {err}" if err else "") + f". Sample: {sample}"), out
