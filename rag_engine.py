
import re
import time
import requests
import psutil
import pandas as pd
from pathlib import Path
from rank_bm25 import BM25Okapi

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "all_document_chunks.csv"

MODEL_NAME = "qwen2.5:1.5b"
OLLAMA_URL = "http://localhost:11434"
TOP_K = 3

STOP_WORDS = set("""
a an the is are was were be been being
of to for in on at by with from and or
as it its what which who when where how
many much does do did can could would should
""".split())


class LocalRAG:

    def __init__(self):
        self.chunks = pd.read_csv(DATA_PATH)
        self.indexes = {}

        for document, group in self.chunks.groupby("document"):
            group = group.reset_index(drop=True)

            self.indexes[document] = {
                "chunks": group,
                "baseline": BM25Okapi([
                    self.tokenize(text)
                    for text in group["text"]
                ]),
                "optimized": BM25Okapi([
                    self.tokenize(text, True)
                    for text in group["text"]
                ])
            }

    @staticmethod
    def tokenize(text, optimized=False):
        tokens = re.findall(r"\b\w+\b", str(text).lower())

        if optimized:
            tokens = [
                token for token in tokens
                if token not in STOP_WORDS
            ]

        return tokens

    def get_documents(self):
        return list(self.indexes.keys())

    def retrieve(self, question, document, mode="optimized"):
        index = self.indexes[document]

        tokens = self.tokenize(
            question,
            optimized=(mode == "optimized")
        )

        if not tokens:
            return []

        scores = index[mode].get_scores(tokens)

        results = index["chunks"].copy()
        results["score"] = scores

        results = results[results["score"] > 0]

        results = results.sort_values(
            "score",
            ascending=False,
            kind="stable"
        ).head(TOP_K)

        return results.to_dict("records")

    def ask(self, question, document, mode="optimized"):

        if not question.strip():
            raise ValueError("Please enter a question.")

        start = time.perf_counter()

        sources = self.retrieve(question, document, mode)

        if not sources:
            answer = "Information not found in the document."

        else:
            context = "\n\n".join(
                f"[Source {i}: PDF Page {source['page_number']}]\n"
                f"{source['text']}"
                for i, source in enumerate(sources, 1)
            )

            prompt = f"""
You are a document question-answering assistant.

RULES:
1. Answer only using the provided document context.
2. Do not invent facts or use outside knowledge.
3. Include relevant PDF page citations.
4. If information is missing, say:
   Information not found in the document.
5. Keep the answer concise and accurate.
6. Report conflicting values with their respective contexts.
7. Do not accept false assumptions in questions.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

            response = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": MODEL_NAME,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_ctx": 2048,
                        "num_predict": 150,
                        "seed": 42
                    }
                },
                timeout=180
            )

            response.raise_for_status()
            answer = response.json()["response"].strip()

        return {
            "answer": answer,
            "sources": sources,
            "response_time": round(
                time.perf_counter() - start, 2
            ),
            "system_ram_percent": psutil.virtual_memory().percent,
            "model": MODEL_NAME,
            "mode": mode
        }


# Backend verification
if __name__ == "__main__":
    engine = LocalRAG()

    print("RAG engine initialized successfully!")
    print("Model:", MODEL_NAME)
    print("Documents:", engine.get_documents())
    print("Total chunks:", len(engine.chunks))
