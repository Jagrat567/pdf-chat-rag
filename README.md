# pdf-chat-rag

Ask questions about a PDF. Built with the Gemini API and Chroma.

## How it works
PDF -> chunks -> embeddings -> Chroma -> top 3 chunks -> answer with sources

## Run
1. `pip install -r requirements.txt`
2. Create `.env` with `GEMINI_API_KEY=your-key`
3. Add your file as `doc.pdf`
4. `python main.py`

Use Python 3.13. Delete the `db` folder when you change the PDF.