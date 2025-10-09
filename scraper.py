import requests
import pandas as pd
import time

BASE_URL = "https://www.drupal.org/api-d7/node.json"
TIMEOUT = 30

def scrape_drupal_issues(project_nid, status, pages=1, limit_per_page=50):
    """Fetch unassigned Drupal 11 issues from API."""
    all_issues = []
    limit_per_page = min(limit_per_page, 50)
    
    for page in range(pages):
        params = {
            "type": "project_issue", "sort": "changed", "direction": "DESC",
            "field_issue_version": "11.x-dev", "field_project": project_nid,
            "field_issue_status": status, "limit": limit_per_page, "page": page
        }
        
        for attempt in range(3):
            try:
                response = requests.get(BASE_URL, params=params, timeout=TIMEOUT)
                response.raise_for_status()
                data = response.json()
                
                if data.get('list'):
                    for issue in data['list']:
                        if not issue.get("field_issue_assigned"):
                            # Build issue URL
                            nid = issue.get("nid", "")
                            project_id = issue.get("field_project", {}).get("id", "")
                            issue_url = f"https://www.drupal.org/project/drupal/issues/{nid}" if project_id == "3060" else f"https://www.drupal.org/project/issues/{project_id}?issue={nid}"
                            
                            all_issues.append({
                                "title": issue.get("title", "N/A"),
                                "nid": nid,
                                "description": issue.get("body", {}).get("value", "").strip(),
                                "status": issue.get("field_issue_status", "N/A"),
                                "assigned_to": "Unassigned",
                                "project_id": project_id,
                                "url": issue_url,
                                "issue_link": issue_url
                            })
                    break
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    print(f"Failed page {page}: {e}")
    
    return pd.DataFrame(all_issues) if all_issues else pd.DataFrame()