# agents.py
"""
AI agents module.
- Uses Hugging Face (HF) models by default for all tasks.
...
"""

from __future__ import annotations
import os
import re
import html
import logging
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any
from dotenv import load_dotenv
import pandas as pd
from transformers import pipeline

load_dotenv()

# optional dependency
try:
    import openai
except Exception:
    openai = None

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ---------- Configuration ----------
MAX_WORKERS = int(os.getenv("AI_MAX_WORKERS", "4"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEFAULT_FREE_SUMMARISER = "sshleifer/distilbart-cnn-12-6"
DEFAULT_FREE_CLASSIFIER = "typeform/distilbert-base-uncased-mnli"
DEFAULT_FREE_TEXTGEN = "google/flan-t5-small"
OPENAI_MODEL = "gpt-3.5-turbo"

_models: Dict[str, Any] = {"loaded": False, "use_openai": False, "hf": {}}

# ---------- Utilities ----------
def clean_html_text(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# ---------- HF model loaders ----------
@lru_cache(maxsize=2)
def _load_hf_summariser():
    try:
        return pipeline("summarization", model=DEFAULT_FREE_SUMMARISER)
    except Exception:
        return pipeline("summarization", model="facebook/bart-base")

# ... (Other HF model loaders remain the same) ...
@lru_cache(maxsize=2)
def _load_hf_classifier():
    try:
        return pipeline("zero-shot-classification", model=DEFAULT_FREE_CLASSIFIER)
    except Exception:
        return pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

@lru_cache(maxsize=2)
def _load_hf_textgen():
    try:
        return pipeline("text2text-generation", model=DEFAULT_FREE_TEXTGEN)
    except Exception:
        return pipeline("text2text-generation", model="google/flan-t5-base")
# ... (End of Other HF model loaders) ...

# ---------- OpenAI setup ----------
def _init_openai_client():
    if openai is None:
        raise RuntimeError("OpenAI package not installed.")
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set.")
    openai.api_key = OPENAI_API_KEY

# ---------- Model Loader ----------
def load_models(use_openai: bool = False):
    global _models
    if _models["loaded"] and _models.get("use_openai") == bool(use_openai):
        logger.info("Models already loaded with requested settings.")
        return

    _models["hf"]["summariser"] = _load_hf_summariser()
    _models["hf"]["classifier"] = _load_hf_classifier()
    _models["hf"]["textgen"] = _load_hf_textgen()

    _models["use_openai"] = False
    if use_openai:
        try:
            _init_openai_client()
            _models["use_openai"] = True
            logger.info("✅ OpenAI enabled (for summary and steps only).")
        except Exception as e:
            logger.warning(f"OpenAI initialisation failed: {e}. Falling back to HF models.")
            _models["use_openai"] = False

    _models["loaded"] = True

# ---------- HF Implementations ----------
def hf_summary(title: str, description: str) -> str:
    """Generates a summary using a Hugging Face model."""
    summariser = _models["hf"]["summariser"]
    # Combine title and description for summarization, ensure it's clean and truncated.
    text = clean_html_text(f"{title}. {description}")[:1200]
    
    # Fallback to a generic message if summarization fails
    fallback_value = "A concise summary could not be generated for this issue." 
    
    try:
        # Run summarization pipeline
        out = summariser(text, max_length=60, min_length=20, do_sample=False, truncation=True)
        
        # Check if the output is valid and return the summary
        if out and isinstance(out, list) and out[0].get("summary_text"):
            return out[0]["summary_text"].strip()
        else:
            logger.warning("HF summarization output was empty or unexpected.")
            return fallback_value # Fallback if output structure is bad
            
    except Exception as e:
        logger.warning(f"HF summarisation failed: {e}")
        return fallback_value # Fallback if exception occurs

# ... (Other HF implementations remain the same) ...
def hf_steps(title: str, description: str) -> str:
    """Suggest actionable steps using a lightweight text2text model.

    Falls back to a short generic checklist if generation fails or is empty.
    """
    textgen = _models["hf"]["textgen"]
    prompt = (
        "You are a Drupal core contributor."

        "Write exactly 3 short, clear steps that a Drupal developer should take to investigate and fix the following issue."
        "Each step should be technically relevant and easy to follow."
        "Do not repeat the issue title or restate the problem; focus only on solution-oriented actions."

        f"Title: {clean_html_text(title)[:200]}\n"
        f"Description: {clean_html_text(description)[:1000]}\n\n"
        "Return numbered steps."
    )

    fallback_steps = (
        "1. Reproduce the issue locally\n"
        "2. Inspect relevant module/config/code paths\n"
        "3. Identify the root cause and prepare a fix\n"
        "4. Add/adjust automated tests\n"
        "5. Submit patch and request review"
    )

    try:
        out = textgen(prompt, max_length=256, do_sample=False)
        if out and isinstance(out, list):
            text = (out[0].get("generated_text") or out[0].get("summary_text") or "").strip()
            if text:
                # Normalise to a numbered list with at least 3 lines
                lines = [l.strip("- •\t ") for l in text.splitlines() if l.strip()]
                if len(lines) >= 3:
                    # ensure numbering
                    normalised = []
                    for idx, line in enumerate(lines, start=1):
                        if re.match(r"^\d+\.", line):
                            normalised.append(line)
                        else:
                            normalised.append(f"{idx}. {line}")
                    return "\n".join(normalised[:6]).strip()
        return fallback_steps
    except Exception as e:
        logger.warning(f"HF steps generation failed: {e}")
        return fallback_steps

def hf_classify(title: str, description: str) -> str:
    """Classify complexity via zero-shot labels with safe defaults."""
    classifier = _models["hf"]["classifier"]
    candidate_labels = ["Easy", "Medium", "Hard", "Very Hard"]
    text = clean_html_text(f"{title}. {description}")[:1200]
    try:
        out = classifier(text, candidate_labels=candidate_labels, multi_label=False)
        labels = out.get("labels") if isinstance(out, dict) else None
        scores = out.get("scores") if isinstance(out, dict) else None
        if labels and scores and len(labels) == len(candidate_labels):
            # pick the top-scoring label
            top_idx = max(range(len(scores)), key=lambda i: scores[i])
            choice = labels[top_idx]
            return choice if choice in candidate_labels else "Medium"
        return "Medium"
    except Exception as e:
        logger.warning(f"HF classify failed: {e}")
        return "Medium"

def hf_time_estimate(title: str, complexity: str, description: str) -> str:
    mapping = {"Easy": "2-4 hours", "Medium": "1-2 days", "Hard": "3-5 days", "Very Hard": "1-2 weeks"}
    return mapping.get(complexity, "1-2 days")

# ---------- OpenAI Summary & Steps ----------
def _openai_chat(prompt: str, max_tokens: int = 150) -> str:
    """Send a chat completion request supporting both legacy and v1 SDKs.

    Tries legacy openai.ChatCompletion first; falls back to new client API.
    """
    # Prefer a modern small model if user left default
    model = os.getenv("OPENAI_MODEL", OPENAI_MODEL)
    try:
        # Legacy SDK path
        if hasattr(openai, "ChatCompletion"):
            resp = openai.ChatCompletion.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.2,
            )
            return resp.choices[0].message.content.strip()
        raise AttributeError("Legacy ChatCompletion not available")
    except Exception:
        # v1+ SDK path
        try:
            from openai import OpenAI  # type: ignore
            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.2,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            raise RuntimeError(f"OpenAI chat call failed: {e}")

def openai_summary(title: str, description: str) -> str:
    """Generates a summary using the OpenAI Chat API."""
    prompt = (
        "Summarise the following Drupal issue clearly in 2–3 sentences."
        "Your summary should:"
        "- Explain what is going wrong and why (the root cause)."
        "- Use simple, technically accurate language."
        "- Mention specific Drupal concepts (modules, forms, APIs, or functions) if they are important."
        "- Avoid copying the title or long code blocks."
        "- Help a developer quickly understand the problem."
        f"Title: {title}\n\n"
        f"Issue Description:\n{clean_html_text(description)[:1000]}"
    )
    try:
        return _openai_chat(prompt, max_tokens=120)
    except Exception as e:
        logger.warning(f"OpenAI summary failed: {e}. Falling back to HF summary.")
        # FALLBACK: Use HF summary, which now has a non-description fallback.
        return hf_summary(title, description) 

def openai_steps(title: str, description: str) -> str:
    """
    Generate a Drupal-style git-diff patch (Step 1) and a one-line technical summary (Step 2),
    or a hint if a confident patch cannot be produced.
    """
    prompt = (
        "You are a senior Drupal core contributor. Given the following issue, produce an exact, working Drupal core code fix "
        "in git-diff format followed by a one-line summary.\n\n"
        "REQUIREMENTS:\n"
        "1. Output EXACTLY two parts only:\n"
        "   Step 1: Code Diff → use ```diff fenced block``` showing valid git diff.\n"
        "   Step 2: Technical Summary → one short human-readable line (<= 25 words).\n"
        "2. diff must start with 'diff --git a/' and include --- and +++ lines with context.\n"
        "3. If you cannot produce a valid diff, write:\n"
        "   Step 1: Hint → specify file and function with a one-line actionable suggestion.\n"
        "   Step 2: Technical Summary → one concise summary.\n"
        "4. Do NOT repeat title or description; only show fix.\n\n"
        f"Issue Title: {title}\n\n"
        f"Issue Description:\n{clean_html_text(description)[:2000]}\n\n"
        "Now produce the output."
    )

    try:
        raw = _openai_chat(prompt, max_tokens=700)
        if not raw:
            raise RuntimeError("Empty OpenAI response")

        cleaned = raw.strip()

        # Detect valid diff blocks flexibly
        diff_match = re.search(r"(```diff[\s\S]+?```|diff --git[\s\S]+?@@[\s\S]+)", cleaned)
        if diff_match:
            diff_block = diff_match.group(1)
            # Try to extract Step 2 if present
            summary_match = re.search(r"Step 2:[^\n]*\n(.*)", cleaned)
            summary = summary_match.group(1).strip() if summary_match else "Technical Summary: Code fix for described issue."

            return f"Step 1: Code Diff\n{diff_block}\n\nStep 2: Technical Summary\n{summary}"

        # Detect “Step 1: Hint”
        if "Step 1: Hint" in cleaned:
            return cleaned

        # Fallback: no diff found
        file_hint = (
            "Step 1: Hint\n"
            "File likely: core/modules/system/src/Controller or related service. "
            "Review where the behaviour originates and apply targeted fix.\n\n"
            "Step 2: Technical Summary\n"
            "No diff returned; investigate related function and apply patch manually."
        )
        return file_hint

    except Exception as e:
        logger.warning(f"OpenAI steps failed or parsing error: {e}")
        hint = hf_steps(title, description)
        return (
            "Step 1: Hint\n"
            f"{hint.splitlines()[0]}\n\n"
            "Step 2: Technical Summary\n"
            "HF fallback provided; review and implement. "
            "git add <file>; git commit -m 'Fix: <short>'; git push"
        )


# ---------- Per-issue Analysis ----------
def _analyse_issue_record(issue: Dict[str, Any], use_openai: bool) -> Dict[str, Any]:
    title = issue.get("title", "")
    description = issue.get("description", "") or ""
    link = issue.get("issue_link", "")

    try:
        # always use HF for complexity/time
        complexity = hf_classify(title, description)
        time_est = hf_time_estimate(title, complexity, description)

        # conditional: OpenAI for summary/steps if enabled
        if use_openai and _models.get("use_openai"):
            summary = openai_summary(title, description)
            steps = openai_steps(title, description)
        else:
            summary = hf_summary(title, description)
            steps = hf_steps(title, description)

    except Exception as e:
        logger.exception(f"Issue analysis failed for '{title}': {e}")
        complexity, time_est, summary, steps = "Medium", "1-2 days", description[:200], "1. Reproduce\n2. Inspect\n3. Patch"

    return {
        "title": title,
        "issue_link": link,
        "complexity": complexity,
        "time_est": time_est,
        "summary": summary,
        "steps_to_solution": steps,
    }

# ---------- Public API ----------
def classify_issues(df: pd.DataFrame, use_openai: bool = False) -> pd.DataFrame:
    if not _models["loaded"]:
        load_models(use_openai=use_openai)

    records = df.to_dict(orient="records")
    results = []
    workers = min(MAX_WORKERS, max(1, len(records)))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_analyse_issue_record, rec, use_openai): rec for rec in records}
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as e:
                logger.warning(f"Worker failed: {e}")

    return pd.DataFrame(results)
