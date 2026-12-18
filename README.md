# PDF editor

1. Install the Tesseract OCR program.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your Groq key (only the Chat tab needs it).
4. `streamlit run app.py`
Command line, no LLM: `python run.py input.pdf plan.json output.pdf`
