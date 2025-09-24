import requests
from bs4 import BeautifulSoup
import pandas as pd

BASE_URL = "https://www.drupal.org/project/issues/drupal?text=&status=1&priorities=All&categories=All&version=any_11.&component=documentation"

def scrape_drupal_issues(base_url: str = BASE_URL, pages: int = 3, limit: int = 20):
    """
    Scrape latest Drupal issues (only unassigned), with pagination support.

    Args:
        base_url (str): Base URL of Drupal issues page.
        pages (int): Number of pages to scrape (default 3).
        limit (int): Max issues per page (default 20 per page).

    Returns:
        pd.DataFrame: DataFrame with issues (title, link, status, assigned_to).
    """
    issues = []

    for page in range(pages):
        url = f"{base_url}&page={page}"
        response = requests.get(url)
        if response.status_code != 200:
            raise Exception(f"Failed to fetch page {page}")

        soup = BeautifulSoup(response.text, "html.parser")

        table = soup.select_one("table.views-table")
        if not table:
            continue

        # Get headers to detect Assigned column dynamically
        headers = [th.get_text(strip=True).lower() for th in table.select("thead th")]

        assigned_index = headers.index("assigned to") if "assigned to" in headers else -1

        rows = table.select("tbody tr")

        for row in rows[:limit]:
            cols = row.find_all("td")
            if len(cols) < 2:
                continue

            issue_title = cols[0].get_text(strip=True)
            issue_link_tag = cols[0].find("a")
            issue_link = issue_link_tag["href"] if issue_link_tag else ""
            status = cols[1].get_text(strip=True)

            # Assigned to column
            assigned_to = ""
            if assigned_index >= 0 and len(cols) > assigned_index:
                assigned_to = cols[assigned_index].get_text(strip=True)

            # Keep only unassigned issues
            if assigned_to == "":
                issues.append({
                    "title": issue_title,
                    "link": f"https://www.drupal.org{issue_link}" if issue_link else "",
                    "status": status,
                    "assigned_to": assigned_to
                })

    return pd.DataFrame(issues)
