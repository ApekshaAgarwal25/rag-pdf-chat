# DocMind — RAG PDF Chat

Chat with your own PDF documents using Retrieval-Augmented Generation (RAG). Runs locally — your documents never leave your machine.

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
- 🔒 Data stays local — no document content sent to third parties except the LLM call itself

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Flask (Python) |
| PDF parsing | PyMuPDF |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB |
| LLM | Groq (`llama-3.3-70b-versatile`) |
| Frontend | Vanilla HTML/CSS/JS |

## How RAG Works Here

1. PDF is split into overlapping ~500-word chunks
2. Each chunk is embedded into a vector using sentence-transformers
3. Vectors are stored in a local ChromaDB collection (one per uploaded PDF)
4. On a question, the query is embedded and matched against stored chunks (cosine similarity)
5. The closest chunks are sent to Groq's Llama 3.3 as context
6. The model answers **grounded only in the retrieved chunks** — not from its own general knowledge

## Setup

### 1. Clone and enter the project
```bash
git clone <your-repo-url>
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
cp .env.example .env
```
Then open `.env` and paste your free Groq API key (get one at [console.groq.com](https://console.groq.com)):
```
GROQ_API_KEY=your-actual-key-here
```

### 5. Run
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

## Project Structure
```
rag-pdf-chat/
├── app.py              ← Flask backend + RAG logic
├── requirements.txt    ← Dependencies
├── .env.example         ← Template for API keys (copy to .env)
├── .gitignore
├── templates/
│   └── index.html      ← Frontend UI
└── uploads/             ← Uploaded PDFs (auto-cleaned after 1 day)
```

## Known Limitations

- Math/equation-heavy PDFs work best when equations are selectable text, not scanned images
- Scanned/image-only PDFs are rejected with a clear error (no OCR support yet)
- In-memory vector store — restarting the server clears all indexed PDFs

## Resume Line

> Built a RAG-based PDF chat system with multi-document support, step-by-step reasoning for numerical problems, and local-only data privacy — using Flask, ChromaDB, sentence-transformers, and Groq's Llama 3.3.

## Deploy for Free

1. Push to GitHub (`.env` and `venv/` are already excluded via `.gitignore`)
2. Go to [render.com](https://render.com) → New Web Service → connect your repo
3. Add `GROQ_API_KEY` as an environment variable in Render's dashboard
4. Deploy — you'll get a live URL like `https://docmind-xxxx.onrender.com`
