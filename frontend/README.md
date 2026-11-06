# RAG-Based AI Research Assistant — Frontend

A modern Next.js 15 web application for querying academic research papers grounded in retrieved passages, powered by a FastAPI backend, PyMuPDF, Sentence Transformers, FAISS vector search, and local Ollama Qwen3 4B inference.

---

## Tech Stack

- **Framework:** [Next.js 15](https://nextjs.org/) (App Router, React 19)
- **Language:** TypeScript 5
- **Styling:** [Tailwind CSS 4](https://tailwindcss.com/)
- **Icons:** [Lucide React](https://lucide.dev/)
- **Backend API:** FastAPI (running on port 8000)
- **RAG Engine:** Sentence Transformers (`all-MiniLM-L6-v2`, 384-d), FAISS (`IndexFlatIP`), Ollama (`qwen3:4b`)

---

## Design System: Dark Oxford-Blue Theme

- **Background:** Deep Oxford blue / dark navy (`#070B14`, `#0A0F1D`)
- **Surfaces & Cards:** Dark blue-gray panels (`#0D1527`, `#111C34`, border `#1E2F52`)
- **Accents:** Electric blue (`#3B82F6`, `#2563EB`)
- **Typography:** High-contrast near-white primary text (`#F8FAFC`), muted blue-gray secondary text (`#94A3B8`)
- **Responsive Layout:** Responsive AppShell supporting desktop persistent sidebar and mobile slide-out navigation.

---

## Application Routes

| Route | Page | Purpose |
|---|---|---|
| `/` | Root Redirect | Seamlessly forwards user traffic to `/dashboard`. |
| `/dashboard` | Research Dashboard | High-level metrics (total PDFs, indexed documents, total chunks, model status), recent papers, quick upload/chat shortcuts, and system specs. |
| `/documents` | Document Library | Comprehensive document management table, file size, page counts, upload timestamps, real-time FAISS indexing status, chunking trigger, deletion with confirmation, and semantic vector similarity search. |
| `/upload` | PDF Upload | Drag-and-drop file upload with validation (25MB limit, .pdf format), automatic FAISS vector indexing toggle, real-time status feedback, and research guidelines. |
| `/chat` | AI Research Chat | Modern research chat workspace with top-k context depth selector, suggested starter questions, anti-fabrication verified citation cards with 1-based page provenance, cosine similarity scores, and expandable retrieved passages context. |
| `/settings` | System Diagnostics | Live overview of backend connection status, model parameters (`qwen3:4b`), embedder specifications (`all-MiniLM-L6-v2`), and chunk parameters (1,000 char size, 200 char overlap). |

---

## Backend API Integration

The frontend communicates with the FastAPI backend through a typed client layer in `lib/api.ts`:

- `GET /health`: Health and operational status check.
- `GET /api/documents`: List uploaded PDF documents and metadata.
- `POST /api/documents/upload`: Upload PDF file (multipart form-data).
- `DELETE /api/documents/{filename}`: Delete PDF document from disk and evict vectors from FAISS.
- `POST /api/documents/{filename}/process`: Text extraction and chunking statistics.
- `POST /api/documents/{filename}/index`: Dense vector embedding generation and FAISS ingestion.
- `GET /api/documents/index/status`: FAISS vector index chunk counts and indexed filenames diagnostics.
- `POST /api/documents/search`: Semantic vector similarity search with cosine similarity scoring.
- `POST /api/query`: Grounded RAG question answering with verified citations and retrieved chunks.

---

## Getting Started

### 1. Environment Configuration

Copy `.env.example` to `.env.local`:

```bash
cp .env.example .env.local
```

Default content:
```env
NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000
```

### 2. Development Server

```bash
npm run dev
```

Visit [http://localhost:3000](http://localhost:3000) in your browser.

### 3. Production Build & Verification

```bash
npm run build
npm run lint
npm test
```
