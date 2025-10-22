# scraper.py
import requests
import pandas as pd
import time
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

BASE_URL = "https://www.drupal.org/api-d7/node.json"
DETAIL_URL = "https://www.drupal.org/api-d7/node/{}.json"
TIMEOUT = 30
HEADERS = {"User-Agent": "DrupalIssueAI/1.0 (contact: your_email@example.com)"}


def fetch_issue_description(nid: str) -> str:
    """Fetch full issue body/description for an issue nid via the D7 node endpoint."""
    try:
        resp = requests.get(DETAIL_URL.format(nid), headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        # D7 API body location can vary; handle common shapes
        body = ""
        b = data.get("body", {})
        if isinstance(b, dict):
            # try both common variants
            if "und" in b and isinstance(b["und"], list) and b["und"]:
                body = b["und"][0].get("value", "")
            else:
                body = b.get("value", "") or ""
        return (body or "").strip()
    except Exception:
        return ""


def scrape_drupal_issues(project_nid: str, status: str, pages: int = 1, limit_per_page: int = 50) -> pd.DataFrame:
    """
    Fetch issues using Drupal API; returns DataFrame with fields:
    title, nid, description, status, project_id, issue_link
    """
    all_issues = []
    limit_per_page = min(limit_per_page, 50)

    for page in range(pages):
        params = {
            "type": "project_issue",
            "sort": "changed",
            "direction": "DESC",
            "field_project": project_nid,
            "limit": limit_per_page,
            "page": page
        }
        if status:
            params["field_issue_status"] = status

        # fewer retries but keep timeout 30s
        for attempt in range(2):
            try:
                resp = requests.get(BASE_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
                resp.raise_for_status()
                data = resp.json()
                issues = data.get("list", []) or []
                for issue in issues:
                    # Keep only unassigned issues (like your original logic)
                    if issue.get("field_issue_assigned"):
                        continue

                    nid = issue.get("nid", "")
                    project_field = issue.get("field_project", {}) or {}
                    project_id = project_field.get("id", "") if isinstance(project_field, dict) else str(project_field)
                    issue_url = issue.get("url", "") or (f"https://www.drupal.org/node/{nid}" if nid else "")

                    # fetch full description (for summarisation)
                    description = fetch_issue_description(nid)

                    all_issues.append({
                        "title": issue.get("title", "N/A"),
                        "nid": nid,
                        "description": description,
                        "status": issue.get("field_issue_status", "N/A"),
                        "assigned_to": "Unassigned",
                        "project_id": project_id,
                        "issue_link": issue_url
                    })
                break
            except Exception as e:
                if attempt < 1:
                    time.sleep(1)
                else:
                    logger.error(f"Failed fetching page {page}: {e}")

    return pd.DataFrame(all_issues)
