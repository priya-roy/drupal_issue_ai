import pandas as pd
import re
import html
import logging
from transformers import pipeline

# Setup
logger = logging.getLogger(__name__)

# Model loader
def load_model(task, primary_model, fallback_model):
    try:
        model = pipeline(task, model=primary_model)
        logger.info(f"Loaded {primary_model} for {task}")
        return model
    except Exception as e:
        logger.warning(f"Failed to load {primary_model}: {e}. Using {fallback_model}.")
        return pipeline(task, model=fallback_model)

# Load models
summarizer = load_model("summarization", "facebook/bart-large-cnn", "facebook/bart-base")
classifier = load_model("zero-shot-classification", "facebook/bart-large-mnli", "typeform/distilbert-base-uncased-mnli")
time_estimator = load_model("text2text-generation", "google/flan-t5-base", "google/flan-t5-small")

# Constants
COMPLEXITY_LABELS = ["Easy", "Medium", "Hard", "Very Hard"]
TIME_FALLBACKS = {
    "Easy": "2-4 hours", "Medium": "1-2 days", 
    "Hard": "3-5 days", "Very Hard": "1-2 weeks"
}

def clean_html_text(text):
    """Clean HTML tags from text."""
    if not text: return ""
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'<span class="project-issue-issue[^>]*>.*?</span>', '', text)
    text = re.sub(r'<a[^>]*>.*?</a>', '', text)
    return re.sub(r'\s+', ' ', text).strip()

def extract_key_info(title, description):
    """Extract problem and solution from issue content."""
    clean_desc = clean_html_text(description)
    full_text = f"{title}. {clean_desc}"
    
    patterns = {'problem': r'Problem[^.]*\.\s*([^.]*\.)', 'solution': r'Proposed resolution[^.]*\.\s*([^.]*\.)'}
    return full_text, {k: re.search(v, full_text, re.IGNORECASE).group(1).strip() 
                      for k, v in patterns.items() if re.search(v, full_text, re.IGNORECASE)}

def classify_complexity(title, extracted_info):
    """Classify issue complexity using AI."""
    classification_text = f"{title}. {extracted_info.get('problem', '')} {extracted_info.get('solution', '')}"[:1000]
    try:
        result = classifier(classification_text, candidate_labels=COMPLEXITY_LABELS, multi_label=False)
        logger.info(f"Complexity: {result['labels'][0]} (score: {result['scores'][0]:.2f})")
        return result['labels'][0]
    except Exception as e:
        logger.warning(f"Complexity classification failed: {e}")
        return "Medium"

def estimate_time(title, complexity, extracted_info):
    """Generate AI-based time estimate."""
    # if not time_estimator:
    #     return TIME_FALLBACKS.get(complexity, "1-2 days")
    
    try:
        prompt = f"""Estimate development time for this Drupal issue:
        Title: {title}
        Complexity: {complexity}
        Problem: {extracted_info.get('problem', 'Not specified')[:200]}
        Solution: {extracted_info.get('solution', 'Not specified')[:200]}
        Provide time estimate as "X-Y time_unit": """
        
        result = time_estimator(prompt, max_length=50, num_return_sequences=1, do_sample=False, truncation=True)
        time_estimate = result[0]['generated_text'].strip()
        
        match = re.search(r'(\d+-\d+\s*(?:hours?|days?|weeks?))', time_estimate, re.IGNORECASE)
        return match.group(1) if match else TIME_FALLBACKS.get(complexity, "1-2 days")
    except Exception as e:
        logger.warning(f"Time estimation failed: {e}")
        return TIME_FALLBACKS.get(complexity, "1-2 days")

def generate_summary(title, full_text, extracted_info):
    """Generate AI summary of the issue."""
    summary_text = f"Problem: {extracted_info.get('problem', '')} Solution: {extracted_info.get('solution', '')}" \
                  if extracted_info.get('problem') and extracted_info.get('solution') else full_text[:1024]
    
    try:
        summary_result = summarizer(summary_text, max_length=80, min_length=30, do_sample=False, truncation=True)
        return re.sub(r'\s+', ' ', summary_result[0]["summary_text"]).strip()
    except Exception as e:
        logger.warning(f"Summarization failed: {e}")
        problem = extracted_info.get('problem', '')
        return f"{title}. Addresses: {problem[:100]}..." if problem else f"{title}. {clean_html_text(full_text)[:120]}..."

def classify_issues(df: pd.DataFrame):
    """Main function to process issues and generate AI analysis."""
    results = []
    
    for index, row in df.iterrows():
        title, description = row.get("title", ""), row.get("description", "")
        logger.info(f"Processing issue {index + 1}: {title[:50]}...")
        
        full_text, extracted_info = extract_key_info(title, description)
        complexity = classify_complexity(title, extracted_info)
        time_est = estimate_time(title, complexity, extracted_info)
        summary = generate_summary(title, full_text, extracted_info)
        
        results.append({
            "title": title,
            "issue_link": row.get("issue_link", row.get("url", "N/A")),
            "complexity": complexity,
            "time_est": time_est,
            "summary": summary
        })
    
    return pd.DataFrame(results)