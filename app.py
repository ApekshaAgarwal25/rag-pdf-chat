from flask import Flask, request, jsonify, render_template, session
import os
import uuid
import time
import threading
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import fitz
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from groq import Groq

load_dotenv()  # reads GROQ_API_KEY from .env file

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(24).hex()
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20MB max

embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.Client(Settings(anonymized_telemetry=False))
llm_client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
# Groq retires models from time to time, so the model name can be changed in .env (GROQ_MODEL)
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
collections = {}

# Track uploaded file paths + upload time, for cleanup
uploaded_files = {}  # session_id -> (filepath, upload_timestamp)
CLEANUP_AGE_SECONDS = 60 * 60 * 24  # delete files older than 1 day


def extract_text_chunks(pdf_path, chunk_size=500, overlap=50):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text() + "\n"
    doc.close()
    words = full_text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def get_or_create_collection(session_id):
    if session_id not in collections:
        collections[session_id] = chroma_client.create_collection(
            name=f"pdf_{session_id}", metadata={"hnsw:space": "cosine"})
    return collections[session_id]


def index_pdf(pdf_path, session_id):
    chunks = extract_text_chunks(pdf_path)
    if len(chunks) == 0:
        # No extractable text — likely a scanned/image-only PDF
        return 0
    collection = get_or_create_collection(session_id)
    try:
        existing = collection.get()
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
    except Exception:
        pass
    embeddings = embedder.encode(chunks).tolist()
    ids = [str(i) for i in range(len(chunks))]
    collection.add(documents=chunks, embeddings=embeddings, ids=ids)
    return len(chunks)


def retrieve_context(query, session_id, top_k=6):
    collection = get_or_create_collection(session_id)
    query_embedding = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results["documents"][0]


def ask_llm(query, context_chunks):
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""You are a helpful assistant. Answer based ONLY on the document context below.
If the answer is not found in the context, say "I couldn't find that in the document."

CONTEXT:
{context}

QUESTION: {query}

RULES:
- If the question involves a calculation, equation, or numerical problem, show your work
  step-by-step before giving the final answer. Do not skip steps.
- If the question asks for MCQ questions, format EXACTLY like this:
Question 1
[question text]
A) [option]
B) [option]
C) [option]
D) [option]
Answer: [correct option]

ANSWER:"""
    request_args = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2500,
    }
    if GROQ_MODEL.startswith("openai/gpt-oss"):
        # gpt-oss models "think" before answering; keep that short so the answer is not cut off
        request_args["reasoning_effort"] = "low"

    try:
        response = llm_client.chat.completions.create(**request_args)
    except Exception as e:
        # Retry once without the reasoning setting if this model/SDK version rejects it
        if "reasoning" not in str(e).lower():
            raise
        request_args.pop("reasoning_effort", None)
        response = llm_client.chat.completions.create(**request_args)

    return response.choices[0].message.content or "I couldn't generate an answer. Please try again."


# ── Background cleanup thread ───────────────────────────────────────────────
def cleanup_old_files():
    """Deletes uploaded PDFs and their vector collections after CLEANUP_AGE_SECONDS."""
    while True:
        time.sleep(600)  # check every 10 minutes
        now = time.time()
        expired = [sid for sid, (_, ts) in uploaded_files.items() if now - ts > CLEANUP_AGE_SECONDS]
        for sid in expired:
            filepath, _ = uploaded_files.pop(sid, (None, None))
            if filepath and os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except Exception:
                    pass
            collections.pop(sid, None)  # drop the in-memory vector collection too
            try:
                chroma_client.delete_collection(name=f"pdf_{sid}")
            except Exception:
                pass


threading.Thread(target=cleanup_old_files, daemon=True).start()


@app.route("/")
def index():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "pdf" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["pdf"]
    if file.filename == "" or not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Please upload a valid PDF"}), 400

    pdf_session_id = str(uuid.uuid4())
    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{pdf_session_id}_{filename}")
    file.save(save_path)

    try:
        chunk_count = index_pdf(save_path, pdf_session_id)

        if chunk_count == 0:
            # No text extracted — clean up immediately, don't keep a dead file around
            os.remove(save_path)
            return jsonify({
                "error": "No readable text found in this PDF. It may be a scanned image "
                         "or contain no selectable text — try a different file."
            }), 400

        uploaded_files[pdf_session_id] = (save_path, time.time())
        return jsonify({"success": True, "chunks": chunk_count, "filename": filename, "session_id": pdf_session_id})
    except Exception:
        app.logger.exception("Failed to process uploaded PDF")
        return jsonify({"error": "Could not process this PDF. Please try a different file."}), 500


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    session_id = data.get("session_id")
    if not query:
        return jsonify({"error": "Empty question"}), 400
    if not session_id or session_id not in collections:
        return jsonify({"error": "Please upload a PDF first"}), 400
    try:
        context_chunks = retrieve_context(query, session_id)
        answer = ask_llm(query, context_chunks)
        return jsonify({"answer": answer, "sources": len(context_chunks)})
    except Exception:
        app.logger.exception("Chat request failed")
        return jsonify({"error": "Something went wrong while generating the answer. Please try again."}), 500


if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    if not os.environ.get("GROQ_API_KEY"):
        print("\n⚠️  WARNING: GROQ_API_KEY not found. Add it to a .env file or set it in your terminal.\n")
    # Debug mode exposes an interactive debugger, so it is opt-in: FLASK_DEBUG=1 python app.py
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=5000)
