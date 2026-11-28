# Information Retrieval Search Engine — Boolean, TF-IDF & Okapi BM25

An end-to-end **Information Retrieval (IR) & Natural Language Processing (NLP)** search engine implemented in **Python**, featuring a custom inverted index, multi-operator Boolean query parsing, Vector Space Model ranking (**TF-IDF**), probabilistic ranking (**Okapi BM25**), and quantitative evaluation across the **Reuters-21578** and **CISI** benchmark datasets.

## Key Features & Architecture
* **NLP Text Preprocessing Pipeline:** Lowercasing, regex punctuation/digit filtering, NLTK tokenization, English stop-word removal, and **Porter Stemming** applied consistently across documents and user queries.
* **Custom Inverted Index:** Maps **21,532 unique stemmed terms** (Reuters-21578) and **6,793 terms** (CISI) to deduplicated, sorted posting lists using Python sets and hash maps for fast lookup.
* **Multi-Model Search Engine:**
  * **Boolean Retrieval:** Custom query processor supporting `AND`, `OR`, and `NOT` set operations over posting lists.
  * **Vector Space Model (TF-IDF):** Represents documents and queries as TF-IDF vectors (`scikit-learn`) and ranks results by **Cosine Similarity**.
  * **Probabilistic Retrieval (Okapi BM25):** Ranks documents using `BM25Okapi` (`rank-bm25`), accounting for term frequency saturation and document length normalization.
* **Benchmark Evaluation Suite:** Evaluates retrieval effectiveness using **Precision**, **Recall**, **F1-score**, and **Mean Average Precision (MAP)** against ground-truth topic labels and relevance judgments (`CISI.REL`).

## Evaluation Results

### Reuters-21578 Corpus (Sample Topic Query: `"interest"`, `top_k=200`)
| Retrieval Model | Precision | Recall | F1-Score | MAP |
| :--- | :---: | :---: | :---: | :---: |
| **Boolean Retrieval** | 0.1723 | **0.3745** | **0.2360** | 0.0723 |
| **TF-IDF (VSM)** | **0.3750** | 0.1569 | 0.2212 | **0.0837** |
| **Okapi BM25** | 0.3250 | 0.1360 | 0.1917 | 0.0564 |

### CISI Dataset (Multi-Query Benchmark, `top_k=100`)
| Retrieval Model | Precision | Recall | F1-Score | MAP |
| :--- | :---: | :---: | :---: | :---: |
| **Boolean Retrieval** | 0.1010 | 0.0061 | 0.0060 | 0.0023 |
| **TF-IDF (VSM)** | **0.1020** | 0.4460 | **0.1515** | 0.1341 |
| **Okapi BM25** | 0.1010 | **0.4632** | 0.1509 | **0.1534** |

> **Key Takeaway:** Ranked retrieval models (`TF-IDF` and `Okapi BM25`) significantly outperform strict Boolean matching on descriptive natural-language queries (CISI), with **BM25** achieving the highest MAP (`0.1534`) due to document-length normalization.

## Tech Stack
* **Language:** Python 3
* **Libraries:** `nltk`, `scikit-learn`, `rank-bm25`, `numpy`, `kagglehub`
* **Datasets:** Reuters-21578 Corpus (`nltk.corpus`), CISI Information Retrieval Dataset

## How to Run
1. Open information_retrieval_search_engine.ipynb in Google Colab or Jupyter Notebook.
2. Install dependencies if running locally: pip install nltk scikit-learn rank-bm25 numpy kagglehub
3. Run all cells sequentially to build the inverted index, test interactive queries across boolean, tfidf, and bm25 modes, and reproduce the evaluation metrics.

## Repository Structure
```text
information-retrieval-search-engine/
│
├── information_retrieval_search_engine.ipynb   # Full pipeline, search CLI & evaluation
└── README.md
