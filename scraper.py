import requests
from bs4 import BeautifulSoup
import pandas as pd

BASE_URL = "https://www.drupal.org/project/issues/drupal?text=&status=1&priorities=All&categories=All&version=any_11.&component=documentation"

def scrape_drupal_issues(url: str = BASE_URL, limit: int = 20):
    """
    Scrape latest Drupal issues (basic info only).
    """
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception("Failed to fetch page")

    soup = BeautifulSoup(response.text, "html.parser")
    issues = []

    # Drupal.org issue table rows
    rows = soup.select("table.views-table tbody tr")

    for row in rows[:limit]:
        cols = row.find_all("td")
        if len(cols) < 2:
            continue

        issue_title = cols[0].get_text(strip=True)
        issue_link = cols[0].find("a")["href"]
        status = cols[1].get_text(strip=True)

        issues.append({
            "title": issue_title,
            "link": f"https://www.drupal.org{issue_link}",
            "status": status
        })

    return pd.DataFrame(issues)
