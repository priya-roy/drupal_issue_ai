# 🤖 Agentic RAG Drupal Issue Helper (MVP)

This project is a **minimal Agentic RAG application** that helps contributors quickly find unassigned Drupal issues, estimate their complexity, and decide which one to work on — without going page by page on Drupal.org.  

It combines **web scraping, LangChain Agents, and LLM classification** with a simple **Streamlit UI**.

---

## 🚀 Features (v1)

- Scrapes latest **unassigned issues** from Drupal.org (documentation component).  
- Uses **LangChain + Ollama (LLM)** for smart classification.  
- Automatically suggests **complexity** (Easy / Medium / Hard) and a **time estimate**.  
- Displays everything in a **Streamlit table** with raw agent output available for debugging.  

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Streamlit** → for UI  
- **LangChain** → agent orchestration  
- **Ollama** → local LLM (tested with `mistral`)  
- **BeautifulSoup4 + Requests** → web scraping  

---

## ⚙️ Setup & Installation

1. **Clone this repository**  
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>


2. Create a virtual environment

    python -m venv venv
    source venv/bin/activate   # Mac/Linux
    venv\Scripts\activate      # Windows

3. Install dependencies

    pip install -r requirements.txt

4. Run Ollama (LLM server)
    Make sure Ollama
    is installed and running a model (e.g., mistral):

    ollama run mistral
5. Start the app

    streamlit run app.py

6. Screenshots
   
    ![screenshot](images/firstpage.png)

    ![screenshot](images/resultpage.png)