# DocMind — RAG PDF Chat

Chat with your own PDF documents using Retrieval-Augmented Generation (RAG). Documents are processed on your own machine: PDF parsing, embeddings and the vector store all run locally, and only the few retrieved text snippets are sent to Groq's API to generate each answer.

![DocMind screenshot](screenshots/main-screenshot.png)

*Multi-document RAG chat with light/dark mode, source-grounded answers, and clean MCQ generation.*

<details>
<summary>See MCQ generation in action</summary>

![MCQ demo](screenshots/mcq-demo.png)

</details>

## Features

- 📄 Upload and chat with multiple PDFs, switch between them instantly
- 🧠 RAG pipeline: chunking → embeddings → vector search → grounded LLM answers
- 📝 MCQ generation with clean formatted output
- 🧮 Step-by-step reasoning for numerical/calculation questions
- 🌙 Light/dark mode toggle
- 🎤 Voice input (Chrome's Web Speech API)
- 📋 One-click copy on every answer
- 🔒 PDFs are stored only on your machine and auto-deleted after one day

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Flask (Python) |
| PDF parsing | PyMuPDF |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB (in-memory) |
| LLM | Groq (`openai/gpt-oss-120b`, configurable with `GROQ_MODEL`) |
| Frontend | Vanilla HTML/CSS/JS |

## How RAG Works Here

1. The PDF is split into overlapping ~500-word chunks
2. Each chunk is embedded into a vector using sentence-transformers
3. Vectors are stored in a local ChromaDB collection (one per uploaded PDF)
4. On a question, the query is embedded and matched against stored chunks (cosine similarity)
5. The 6 closest chunks are sent to the Groq-hosted LLM as context
6. The model is instructed to answer **only from the retrieved chunks**, and to say so when the answer is not in the document

## Setup

### 1. Clone and enter the project
```bash
git clone https://github.com/ApekshaAgarwal25/rag-pdf-chat.git
cd rag-pdf-chat
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your API key
Copy the example env file and add your key:
```bash
cp .env.example .env            # Windows: copy .env.example .env
```
Then open `.env` and paste your free Groq API key (get one at [console.groq.com](https://console.groq.com)):
```
GROQ_API_KEY=your-actual-key-here
```

### 5. Run
```bash
python app.py
```
Open **http://localhost:5000** in your browser. The first run downloads the embedding model, so it takes a little longer. For development with auto-reload, set `FLASK_DEBUG=1` before running (PowerShell: `$env:FLASK_DEBUG=1; python app.py`).

## Project Structure
```
rag-pdf-chat/
├── app.py               ← Flask backend + RAG logic
├── requirements.txt     ← Dependencies
├── .env.example         ← Template for API keys (copy to .env)
├── .gitignore
├── templates/
│   └── index.html       ← Frontend UI
├── screenshots/         ← Images used in this README
└── uploads/             ← Uploaded PDFs (auto-cleaned after 1 day)
```

## Known Limitations

- Math/equation-heavy PDFs work best when equations are selectable text, not scanned images
- Scanned/image-only PDFs are rejected with a clear error (no OCR support yet)
- The vector store is in memory, so restarting the server clears all indexed PDFs
- Answers report how many chunks were used but do not yet cite page numbers

## Future Improvements

- Page-number citations and highlighted source snippets for every answer
- Persistent vector store so indexed PDFs survive a restart
- OCR support for scanned PDFs
- A small evaluation set to measure retrieval quality

## Author

**Apeksha Agarwal** — 3rd-year B.Tech (AI & ML), BIT Mesra · [GitHub](https://github.com/ApekshaAgarwal25)
