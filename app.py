import streamlit as st
from scraper import scrape_drupal_issues
from agents import classify_issues

st.set_page_config(page_title="Drupal Issue AI Helper", layout="wide")

st.title("🔎 Drupal Issue AI Helper")
st.write("Click the button to fetch and analyse the latest Drupal issues.")

if st.button("Suggest Issues for Today"):
    with st.spinner("Fetching issues..."):
        issues_df = scrape_drupal_issues()

    with st.spinner("Analysing with AI Agent..."):
        analysed_df = classify_issues(issues_df)

    st.success("Here are 10 issues you can work on today:")
    st.dataframe(analysed_df.head(10), use_container_width=True)
