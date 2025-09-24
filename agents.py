import pandas as pd

def classify_issues(df: pd.DataFrame):
    """
    Rule-based agent to classify Drupal issues into Easy, Medium, Hard.
    Criteria:
      - Easy: typos, docs, text fixes, configuration changes
      - Medium: tests, UI, CSS/JS, simple bug fixes
      - Hard: APIs, services, database, deprecation, architectural changes
    """
    results = []
    for _, row in df.iterrows():
        title = row["title"].lower()

        # Easy issues
        if any(word in title for word in ["typo", "doc", "documentation", "text", "grammar", "comment"]):
            complexity = "Easy"
            time_est = "1.0 hr"
        elif any(word in title for word in ["config", "setting", "label"]):
            complexity = "Easy"
            time_est = "2 hr"

        # Medium issues
        elif any(word in title for word in ["test", "css", "javascript", "js", "theme", "ui", "frontend"]):
            complexity = "Medium"
            time_est = "2.5–3 hrs"
        elif any(word in title for word in ["form", "validation", "hook", "cache"]):
            complexity = "Medium"
            time_est = "3–4 hrs"

        # Hard issues
        elif any(word in title for word in ["api", "service", "database", "entity", "deprecate", "architecture", "kernel", "plugin"]):
            complexity = "Hard"
            time_est = "6–8 hrs"
        else:
            # Default to Medium if unsure
            complexity = "Medium"
            time_est = "3 hrs"

        results.append({
            "title": row["title"],
            "link": row["link"],
            "status": row["status"],
            "complexity": complexity,
            "time_est": time_est
        })

    return pd.DataFrame(results)
