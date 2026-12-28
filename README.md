Intelligence without boundaries. Privacy without compromise.
Bringing AI-powered institutional knowledge directly to your device.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-Qwen2.5_1.5B-615CED)
![Ollama](https://img.shields.io/badge/Inference-Ollama-black)
![BM25](https://img.shields.io/badge/Retrieval-BM25-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![RAG](https://img.shields.io/badge/Architecture-RAG-7C3AED)
![Offline](https://img.shields.io/badge/Mode-Offline-success)
![Status](https://img.shields.io/badge/Status-Prototype-orange)


# CampusIQ — On-Device Campus Intelligence

> Private. Local. Intelligent. AI-powered institutional knowledge at your fingertips.

Developed for the **Reducate.ai — AI and Data Science Internship Assignment**.

## Project Overview

CampusIQ is a privacy-focused document intelligence assistant that enables universities to access institutional knowledge through natural language queries.

The application uses Retrieval-Augmented Generation (RAG) with a lightweight, locally hosted language model to generate document-grounded answers without relying on paid APIs or cloud-based inference.

## Key Features

- Fully on-device AI inference
- Lightweight Qwen2.5 1.5B language model
- Multi-document question answering
- BM25-based document retrieval
- Page-level supporting evidence
- Baseline and optimized retrieval configurations
- Interactive Streamlit dashboard
- Performance monitoring and evaluation
- Offline functionality tested
- No paid API dependency

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Language Model | Qwen2.5 1.5B |
| Local Inference | Ollama |
| Retrieval Algorithm | BM25 |
| PDF Processing | PyMuPDF |
| User Interface | Streamlit |
| Data Processing | Pandas, NumPy |
| Performance Monitoring | psutil |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git and GitHub |

## System Architecture

```mermaid
flowchart TD
    A[Institutional PDF Documents] --> B[Text Extraction]
    B --> C[Text Cleaning]
    C --> D[Document Chunking]
    D --> E[BM25 Indexing]
    F[User Question] --> G[Query Processing]
    E --> H[Relevant Passage Retrieval]
    G --> H
    H --> I[Local Qwen2.5 1.5B Model]
    I --> J[Generated Answer]
    H --> K[Supporting Evidence]
    J --> L[CampusIQ Interface]
    K --> L
```

## Knowledge Base

| Document | Pages |
|---|---:|
| AICTE Model Curriculum | 181 |
| Coding Pro QA Automation Brochure | 14 |
| Total | 195 |

- Total indexed document chunks: 369
- Chunk size: 150 words
- Chunk overlap: 20 words

The AICTE curriculum serves as the primary evaluation document. The Coding Pro brochure provides an additional company-specific demonstration.

## Installation and Setup

### Prerequisites

- Python 3.13
- Git
- Ollama
- Internet connection for initial downloads

### Step 1: Clone the Repository

```bash
git clone https://github.com/Pooja27-web/CampusIQ-OnDevice-AI.git
cd CampusIQ-OnDevice-AI
```

### Step 2: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Download the Local AI Model

Download Ollama from https://ollama.com/download

```bash
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running before launching the application.

### Step 4: Launch CampusIQ

```bash
python -m streamlit run app.py
```

Open the local Streamlit address displayed in the terminal.

After the initial installation and model download, document inference can operate without an internet connection.

## Evaluation Methodology

The evaluation dataset consists of 25 questions:

- 10 Easy Questions
- 10 Hard Questions
- 5 Out-of-Document Questions

Two retrieval configurations were evaluated:

**Baseline:** Standard BM25 retrieval.

**Optimized:** BM25 retrieval with stopword removal.

The controlled comparison maintains the same language model, prompt, chunk size and number of retrieved passages.

## Preliminary Performance Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| Matched Questions | 21 | 21 |
| Strict Answer Accuracy | 42.86% | 47.62% |
| Average Response Time | 21.68 sec | 19.92 sec |
| Reference-Page Retrieval Rate | 45% | 55% |
| Incorrect Answer Rate | 47.62% | 47.62% |
| Average System RAM Usage | 90.14% | 91.58% |
| Recorded Ollama Process Memory | 62.77 MB | 55.49 MB |

### Key Findings

- Strict answer accuracy improved by 4.76 percentage points.
- Average response time decreased by approximately 8.1%.
- Reference-page retrieval improved by 10 percentage points.
- Stopword removal improved retrieval performance but did not eliminate incorrect answers.

These preliminary results are based on 46 recorded inference runs and 21 matched question pairs. Four optimized runs remain unverified.

Incorrect answer rate is not equivalent to hallucination rate. Recorded process memory is approximate and may not capture the complete model footprint or peak memory usage.

## Failure Analysis

| Failure | Observed Problem | Proposed Improvement |
|---|---|---|
| Publication Year | Incorrect year generated from unrelated retrieved information | Metadata-aware retrieval |
| Curriculum Credits | Failure to reconcile conflicting credit requirements | Conflict detection and numerical validation |
| Capstone Credits | Incorrect interpretation of semester-wise credit allocation | Table-aware extraction and structured reasoning |

## University Market Research

A weighted scoring framework was developed to identify 25 Indian private universities with potential suitability for AI-enabled campus solutions.

### Scoring Framework

| Evaluation Criterion | Weight |
|---|---:|
| Technology and AI Readiness | 25% |
| Placement Ecosystem | 20% |
| Institutional Scale | 20% |
| Digital Infrastructure | 15% |
| Industry Collaboration | 10% |
| Innovation Ecosystem | 10% |
| Total | 100% |

### Preliminary Top Five Universities

| Rank | University | Score |
|---|---|---:|
| 1 | Chandigarh University | 94/100 |
| 2 | Amity University, Noida | 93/100 |
| 3 | Lovely Professional University | 90/100 |
| 4 | UPES, Dehradun | 79/100 |
| 5 | PES University, Bengaluru | 78/100 |

The scoring framework considers institutional scale, technology adoption, placement requirements and potential alignment with AI-enabled campus products.

Scores are preliminary research-based suitability estimates, not confirmed purchasing intent. Some institutional data and sources require further verification.

The detailed scoring sheet is available in the research folder.

## Repository Structure

```text
CampusIQ-OnDevice-AI/
│
├── .streamlit/
│   └── config.toml
├── data/
├── evaluation/
│   ├── evaluation_questions.csv
│   ├── formal_evaluation_results.csv
│   ├── graded_evaluation_results.csv
│   └── failure_analysis.csv
├── research/
│   └── university_scoring.xlsx
├── 01_local_model_test.ipynb
├── 02_document_processing.ipynb
├── 03_rag_pipeline.ipynb
├── 04_bm25_optimization.ipynb
├── 05_model_evaluation.ipynb
├── rag_engine.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Why On-Device AI Matters

Universities handle academic documents, institutional policies and potentially sensitive student information.

On-device AI offers:

- Greater control over institutional data
- Reduced dependence on external AI providers
- Offline accessibility
- No recurring cloud inference API charges
- Opportunities for institution-specific customization

CampusIQ demonstrates these benefits through a working local prototype.

## Hardware Environment

The application was developed and tested on:

- Processor: Intel Core i5-8265U
- RAM: 8 GB
- Graphics: Intel UHD Graphics 620
- Operating System: Windows
- Inference: Local CPU-based execution

## Current Limitations

- Complex numerical tables can produce incorrect answers.
- Conflicting document information requires stronger validation.
- Generated citations are not consistently reliable.
- CPU-based inference introduces response latency.
- The application is a functional prototype, not a production-ready institutional platform.
- Fresh installation time depends on hardware and download speed.

## Future Roadmap

- Hybrid semantic and keyword retrieval
- Table-aware document extraction
- Improved hallucination detection
- Automated citation validation
- Institutional document management
- Role-based access controls
- More comprehensive evaluation and memory profiling

## AI Assistance Disclosure

| AI Tool | Purpose |
|---|---|
| ChatGPT | Development assistance, debugging, evaluation design, preliminary grading and documentation |
| Gemini | University market research and scoring assistance |
| Qwen2.5 1.5B | Local document question answering |

AI-assisted research and evaluation require human verification. CampusIQ does not use external cloud AI services during local document inference.

## Developer

**Poojashree H**

BCA — Data Science  
Alliance University, Bengaluru, India

- GitHub: https://github.com/Pooja27-web
- LinkedIn: https://www.linkedin.com/in/poojashree-harish-kumar/

---

**CampusIQ — Bringing institutional intelligence closer to the institution.**

Developed for the Reducate.ai AI and Data Science Internship Assignment.
