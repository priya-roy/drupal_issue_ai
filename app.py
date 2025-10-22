# app.py
import os
import streamlit as st
import pandas as pd
from scraper import scrape_drupal_issues
import agents

# Streamlit page config
st.set_page_config(page_title="Drupal 11 Issue Helper", layout="wide")
st.title("🔎 Drupal 11 Issue Helper")

# ---- Filters (unchanged) ----
col1, col2 = st.columns(2)
with col1:
    project_name = st.selectbox("Project", [
        "Drupal core", "Drupal AI Initiative", "Drupal Canvas",
        "AI (Artificial Intelligence)", "Editor Advanced link"
    ], index=0)
with col2:
    status_name = st.selectbox("Status", [
        "Active", "Needs work", "Needs review", "Fixed",
        "Closed (duplicate)", "Postponed", "All Statuses"
    ], index=2)

# Project & status mapping (unchanged)
PROJECT_NIDS = {
    "Drupal core": "3060",
    "Drupal AI Initiative": "3528462",
    "Drupal Canvas": "2431121",
    "AI (Artificial Intelligence)": "3346420",
    "Editor Advanced link": "2608400"
}
STATUS_CODES = {
    "Active": "1", "Needs work": "13", "Needs review": "8",
    "Fixed": "2", "Closed (duplicate)": "3", "Postponed": "4", "All Statuses": ""
}

# Option: use OpenAI for selected tasks (classification & time estimation)
use_openai_env = os.getenv("USE_OPENAI", "false").lower() in ("1", "true", "yes")
openai_toggle = st.checkbox("Use OpenAI models (limited tokens)", value=use_openai_env)
if openai_toggle and not os.getenv("OPENAI_API_KEY"):
    st.warning("OpenAI key not found in environment. Set OPENAI_API_KEY to enable OpenAI usage.")

# Cache the API fetch for a short time to avoid repeated network calls for same filters
@st.cache_data(ttl=300)
def cached_scrape(project_nid, status, pages, limit_per_page):
    return scrape_drupal_issues(project_nid=project_nid, status=status, pages=pages, limit_per_page=limit_per_page)

# Main interaction
if st.button("🔍 Search Issues", type="primary"):
    with st.spinner("Fetching and preparing issues..."):
        try:
            # 1) Fetch using original filters (API)
            issues_df = cached_scrape(
                project_nid=PROJECT_NIDS[project_name],
                status=STATUS_CODES[status_name],
                pages=1,
                limit_per_page=50
            )
        except Exception as e:
            st.error(f"Error while fetching issues: {e}")
            issues_df = pd.DataFrame()

    if issues_df.empty:
        st.warning("No unassigned issues found for the selected filters.")
    else:
        # 2) Shuffle and select 10 issues (sample)
        issues_selected = issues_df.sample(frac=1, random_state=None).head(10).reset_index(drop=True)
        st.info(f"Selected {len(issues_selected)} issues (random sample) for AI analysis.")

        # 3) Load models (cached)
        with st.spinner("Loading AI models..."):
            try:
                agents.load_models(use_openai=openai_toggle)
            except Exception as e:
                st.error(f"Failed to load AI models: {e}")
                raise

        # 4–6) Analyse only the 10 selected issues
        with st.spinner("Analysing selected issues with AI..."):
            try:
                analysed_df = agents.classify_issues(issues_selected, use_openai=openai_toggle)
            except Exception as e:
                st.error(f"AI analysis failed: {e}")
                analysed_df = pd.DataFrame()

        if analysed_df.empty:
            st.warning("AI analysis returned no results.")
        else:
            # Ensure display ordering and add Sr No.
            analysed_df = analysed_df.reset_index(drop=True)
            analysed_df.insert(0, "Sr No.", range(1, len(analysed_df) + 1))
            st.success(f"Found {len(analysed_df)} analysed issues for {project_name}")

            display_df = analysed_df[[
                "Sr No.", "title", "summary", "steps_to_solution", "issue_link", "complexity", "time_est"
            ]]

            st.dataframe(
                display_df,
                use_container_width=True,
                column_config={
                    "Sr No.": st.column_config.NumberColumn("Sr No.", width="small"),
                    "issue_link": st.column_config.LinkColumn("URL"),
                    "title": st.column_config.TextColumn("Title", width="medium"),
                    "summary": st.column_config.TextColumn("Summary", width="large"),
                    "steps_to_solution": st.column_config.TextColumn("Steps to Solution", width="large"),
                    "complexity": st.column_config.TextColumn("Complexity", width="small"),
                    "time_est": st.column_config.TextColumn("Estimated Time", width="small")
                },
                hide_index=True
            )

            # Download CSV
            csv = analysed_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Results",
                csv,
                file_name=f"drupal_issues_{project_name.lower().replace(' ', '_')}.csv",
                mime="text/csv"
            )
