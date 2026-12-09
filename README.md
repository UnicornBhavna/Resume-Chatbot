# BhavBot — Resume Chatbot

A Streamlit RAG chatbot that answers questions using the resume in `Bhavna.pdf`.

## Refreshing the chatbot after a resume update

1. Replace the root-level `Bhavna.pdf` with the latest selectable-text resume.
2. Rebuild the vector store from the repository root:

   ```bash
   python Backend.py
   ```

3. Commit `Bhavna.pdf`, `faiss.index`, and `metadata.pkl` together, then redeploy/restart the Streamlit app.

`Backend.py` extracts text from every page and creates general-purpose chunks, rather than relying on hard-coded job titles, dates, education details, or a stale professional summary. It uses the same `paraphrase-MiniLM-L6-v2` embedding model as `app.py`; rerunning it refreshes the index and metadata for the latest PDF. If the PDF is image-only, OCR it to a selectable-text PDF before rebuilding.

## Run locally

Install dependencies from `requirements_Local.txt` (or `requirements.txt` for deployment), configure `OPENAI_API_KEY` in Streamlit secrets, then run:

```bash
streamlit run app.py
```
