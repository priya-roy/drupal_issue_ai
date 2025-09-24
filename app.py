import streamlit as st
from scraper import scrape_drupal_issues
from agents import classify_issues
import pandas as pd

st.set_page_config(page_title="Drupal Issue AI Helper", layout="wide")

st.title("🔎 Drupal Issue AI Helper")
st.write("Click the button to fetch and analyse the latest unassigned Drupal issues.")

if st.button("Suggest Issues for Today"):
    with st.spinner("Fetching issues..."):
        issues_df = scrape_drupal_issues(pages=3, limit=20)  # Fetch multiple pages

    if issues_df.empty:
        st.warning("No unassigned issues found.")
    else:
        with st.spinner("Analysing with AI Agent..."):
            analysed_df = classify_issues(issues_df)

            # Split by complexity
            easy_df = analysed_df[analysed_df["complexity"] == "Easy"]
            medium_df = analysed_df[analysed_df["complexity"] == "Medium"]
            hard_df = analysed_df[analysed_df["complexity"] == "Hard"]

            # Sample issues from each complexity
            selected_issues = pd.concat([
                easy_df.sample(n=min(3, len(easy_df))),
                medium_df.sample(n=min(4, len(medium_df))),
                hard_df.sample(n=min(3, len(hard_df)))
            ]).reset_index(drop=True)

            # Shuffle the final list so they are not grouped by complexity
            final_issues = selected_issues.sample(frac=1).reset_index(drop=True)

            st.success("Here are 10 issues you can work on today (3 Easy, 4 Medium, 3 Hard):")
            st.dataframe(final_issues, use_container_width=True)
