import streamlit as st
import pandas as pd
from scraper import scrape_drupal_issues
from agents import classify_issues

# Setup
st.set_page_config(page_title="Drupal 11 Issue Helper", layout="wide")
st.title("🔎 Drupal 11 Issue Helper")

# Filters
col1, col2 = st.columns(2)
with col1:
    project_name = st.selectbox("Project", [
        "Drupal core", "Drupal AI Initiative", "Drupal Canvas", "AI (Artificial Intelligence)", "Editor Advanced link"
    ], index=0)
with col2:
    status_name = st.selectbox("Status", [
        "Active", "Needs work", "Needs review", "Fixed", 
        "Closed (duplicate)", "Postponed", "All Statuses"
    ], index=2)

# Project mapping
PROJECT_NIDS = {
    "Drupal core": "3060","Drupal AI Initiative" :"3528462", "Drupal Canvas": "2431121",
    "AI (Artificial Intelligence)": "3346420", "Editor Advanced link": "2608400"
}
STATUS_CODES = {
    "Active": "1", "Needs work": "13", "Needs review": "8",
    "Fixed": "2", "Closed (duplicate)": "3", "Postponed": "4", "All Statuses": ""
}

# Fetch button
if st.button("🔍 Search Issues", type="primary"):
    with st.spinner("Fetching and analyzing issues..."):
        try:
            issues_df = scrape_drupal_issues(
                project_nid=PROJECT_NIDS[project_name],
                status=STATUS_CODES[status_name],
                pages=1,
                limit_per_page=30
            )
            
            if not issues_df.empty:
                analysed_df = classify_issues(issues_df)
                # Shuffle and limit to 10 issues
                analysed_df = analysed_df.sample(frac=1).head(10)
                analysed_df['Sr No.'] = range(1, len(analysed_df) + 1)
                
                # Display results
                st.success(f"Found {len(analysed_df)} issues for {project_name}")
                
                # Table with required columns
                display_df = analysed_df[[
                    'Sr No.', 'title', 'summary', 'issue_link', 'complexity', 'time_est'
                ]]
                
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    column_config={
                        "Sr No.": st.column_config.NumberColumn("Sr No.", width="small"),
                        "issue_link": st.column_config.LinkColumn("URL"),
                        "title": st.column_config.TextColumn("Title", width="medium"),
                        "summary": st.column_config.TextColumn("Summary", width="large"),
                        "complexity": st.column_config.TextColumn("Complexity", width="small"),
                        "time_est": st.column_config.TextColumn("Estimated Time", width="small")
                    },
                    hide_index=True
                )
                
                # Download option
                csv = analysed_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Download Results", 
                    csv, 
                    file_name=f"drupal_issues_{project_name.lower().replace(' ', '_')}.csv", 
                    mime="text/csv"
                )
            else:
                st.warning("No unassigned issues found. Try different filters.")
                
        except Exception as e:
            st.error(f"Error: {e}")