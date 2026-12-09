## Amity University Bengaluru — College LLM Assistant

An open-source, domain-specific **College AI Assistant** built with a **Hybrid RAG (Retrieval-Augmented Generation)** engine and a **LoRA/QLoRA fine-tuning pipeline**, using **Amity University Bengaluru** as the reference campus.

Designed to be **clone-and-run locally without paid API keys**, while supporting **Ollama (local LLMs), Google Gemini, OpenAI, and custom LoRA fine-tuned models**.

---

## Key Features

- **Hybrid Retrieval Engine (`BM25 + TF-IDF` / Optional Embeddings):** Fast, accurate retrieval over markdown campus documents with section-level metadata and source citations.
- **Pluggable LLM Backends:**
  - `extractive` *(default)* — Zero-API-key grounded answer synthesizer for instant offline testing and demos.
  - `ollama` — Run open-weight models locally (e.g., `llama3.2`, `qwen2.5`, `mistral`).
  - `gemini` — Google Gemini API support.
  - `openai` — OpenAI or any OpenAI-compatible endpoint (vLLM, LM Studio, Groq, Together).
- **Web Chat UI & REST API:** FastAPI backend with a modern single-page chat interface, sample prompts, and clickable source citations.
- **CLI Mode:** Interactive terminal chat or single-query mode via `cli.py`.
- **LoRA / QLoRA Fine-Tuning Pipeline:** Curated instruction-tuning dataset (`data/finetune/amity_qa.jsonl`) + `SFTTrainer` training script for customizing open-weight models.
- **Easy Adaptation:** Swap the markdown files in `data/knowledge_base/` to adapt this project for **any college or university** (see [docs/CUSTOMIZING_FOR_YOUR_COLLEGE.md](docs/CUSTOMIZING_FOR_YOUR_COLLEGE.md)).

---

## Project Structure

```text
amity-bengaluru-llm/
├── .github/workflows/
│   └── ci.yml                       # Automated pytest CI workflow
├── data/
│   ├── knowledge_base/              # Curated campus markdown documents
│   │   ├── 01_university_overview.md
│   │   ├── 02_schools_and_programs.md
│   │   ├── 03_admissions_and_scholarships.md
│   │   ├── 04_campus_facilities_and_hostels.md
│   │   ├── 05_placements_and_student_life.md
│   │   └── 06_faqs.md
│   └── finetune/
│       └── amity_qa.jsonl           # Instruction-tuning dataset (JSONL)
├── docs/
│   └── CUSTOMIZING_FOR_YOUR_COLLEGE.md
├── src/amity_llm/
│   ├── __init__.py
│   ├── api.py                       # FastAPI server + static web UI mount
│   ├── assistant.py                 # CollegeLLM RAG orchestrator
│   ├── chunker.py                   # Markdown heading-aware chunker
│   ├── config.py                    # Environment configuration
│   ├── llm_backend.py               # Extractive / Ollama / Gemini / OpenAI backends
│   └── retriever.py                 # Hybrid BM25 + TF-IDF retriever
├── training/
│   ├── prepare_dataset.py           # Build train/val splits for fine-tuning
│   └── finetune_lora.py             # QLoRA/LoRA fine-tuning with PEFT + TRL
├── web/
│   ├── index.html                   # Interactive chat UI
│   ├── styles.css
│   └── app.js
├── tests/                           # Unit and integration tests
├── cli.py                           # Interactive CLI & one-shot query runner
├── .env.example
├── .gitignore
├── LICENSE
├── requirements.txt
└── requirements-train.txt
```

---

## Quickstart

### 1. Clone and Install

```bash
git clone https://github.com/<your-username>/amity-bengaluru-llm.git
cd amity-bengaluru-llm
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment (Optional)

By default, the assistant runs in `extractive` mode with **no API key required**. To use an LLM provider, copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Set `LLM_PROVIDER` to `ollama`, `gemini`, or `openai` and provide the corresponding model/API key.

### 3. Run the Web App

```bash
uvicorn amity_llm.api:app --app-dir src --reload --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### 4. Run the CLI

```bash
# Interactive chat
python cli.py

# Single question
python cli.py --query "What B.Tech specializations are offered at Amity Bengaluru?"
```

---

## Fine-Tuning Your Own College LLM (LoRA / QLoRA)

If you have a GPU (or use Google Colab), you can fine-tune an open-weight model such as `Qwen/Qwen2.5-3B-Instruct` or `meta-llama/Llama-3.2-3B-Instruct`:

```bash
pip install -r requirements-train.txt

# 1. Prepare train/val splits from the Q&A dataset
python training/prepare_dataset.py --input data/finetune/amity_qa.jsonl --output-dir data/finetune/splits

# 2. Dry-run to validate formatting without GPU
python training/finetune_lora.py --dry-run

# 3. Launch LoRA training
python training/finetune_lora.py \
  --model-name Qwen/Qwen2.5-3B-Instruct \
  --train-file data/finetune/splits/train.jsonl \
  --val-file data/finetune/splits/val.jsonl \
  --output-dir outputs/amity-lora
```

---

## Running Tests

```bash
pytest
```

---

## Disclaimer

This repository uses **Amity University Bengaluru** as an educational example for building a college-focused LLM + RAG system. Program offerings, fees, eligibility criteria, and admission timelines change every academic cycle—always verify official details on the official Amity University Bengaluru website.

## License

MIT License — see [LICENSE](LICENSE).
