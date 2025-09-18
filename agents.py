import pandas as pd

def classify_issues(df: pd.DataFrame):
    """
    Dummy agent logic: classify issues with simple rules.
    Later we will replace with LangChain + LLM.
    """
    results = []
    for _, row in df.iterrows():
        title = row["title"].lower()

        # Rule-based complexity estimation
        if "typo" in title or "doc" in title:
            complexity = "Easy"
            time_est = "0.5 hr"
        elif "test" in title:
            complexity = "Medium"
            time_est = "2 hrs"
        else:
            complexity = "Hard"
            time_est = "5 hrs"

        results.append({
            "title": row["title"],
            "link": row["link"],
            "status": row["status"],
            "complexity": complexity,
            "time_est": time_est
        })
    return pd.DataFrame(results)
