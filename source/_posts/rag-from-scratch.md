---
published: false
title: "RAG from Scratch: Building a Retrieval Pipeline Without Frameworks"
date: 2025-12-22
tags:
  - machine-learning
  - llm
  - rag
  - pytorch
categories:
  - Machine Learning
---

Most RAG tutorials use LangChain or LlamaIndex. Those are fine for production, but they hide the mechanics. If you want to understand what retrieval-augmented generation actually does, build it yourself.

This post implements a complete RAG pipeline in pure Python: embed documents, build a vector index, retrieve relevant context, and generate answers. No frameworks, no vector databases. Just NumPy, a sentence transformer, and a small LLM.

<!-- more -->

![RAG pipeline: query, embed, retrieve, augment, generate](/images/rag/rag-pipeline.png)

## What RAG Actually Does

RAG solves a fundamental LLM limitation: the model only knows what was in its training data. If you ask about your company's internal docs, your personal notes, or anything published after the training cutoff, it will hallucinate.

The fix is simple: before generating, search a document collection for relevant context and stuff it into the prompt.

```
User question → Embed → Search documents → Top-k results → Prompt + context → LLM → Answer
```

There are four components to build:
1. **Embedding**: convert text to vectors
2. **Indexing**: store vectors for fast search
3. **Retrieval**: find the most relevant documents
4. **Generation**: answer the question using retrieved context

## 1. Embedding

We need a model that maps text to dense vectors where similar meanings are close together. Sentence transformers are purpose-built for this:

```python
from transformers import AutoTokenizer, AutoModel

model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

def embed_texts(texts, tokenizer, model):
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc)
    # Mean pooling over token embeddings
    mask = enc["attention_mask"].unsqueeze(-1).float()
    return (out.last_hidden_state * mask).sum(1) / mask.sum(1)
```

Mean pooling averages all token embeddings, weighted by the attention mask. This gives us a single vector per document. MiniLM-L6-v2 produces 384-dimensional vectors and runs in milliseconds.

## 2. Indexing (Just NumPy)

For a small corpus, you don't need FAISS or a vector database. A NumPy array works:

```python
doc_embeddings = embed_texts([d["text"] for d in docs], tokenizer, model)
# Shape: (num_docs, 384)
```

That's the entire index. For 15 documents, this is a 15x384 matrix. Even for 10,000 documents, this fits in memory and search takes microseconds.

## 3. Retrieval

Cosine similarity between the query embedding and all document embeddings:

```python
def retrieve(query_emb, doc_embs, k=3):
    query_norm = query_emb / np.linalg.norm(query_emb)
    doc_norms = doc_embs / np.linalg.norm(doc_embs, axis=1, keepdims=True)
    scores = doc_norms @ query_norm.T
    top_k = np.argsort(scores.squeeze())[::-1][:k]
    return top_k, scores.squeeze()[top_k]
```

This is brute-force search. It compares the query against every document. For millions of documents you'd use approximate nearest neighbors (FAISS, Annoy, ScaNN), but for thousands of documents brute force is fast enough.

## 4. Generation

Concatenate the retrieved documents into the prompt and let the LLM answer:

```python
context = "\n\n".join(f"[{d['title']}]: {d['text']}" for d in retrieved_docs)
prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
```

The model sees the relevant context right in the prompt. No fine-tuning needed.

## Results

Testing on a corpus of 15 Python documentation snippets with 15 queries:

| Metric | Value |
|--------|-------|
| Retrieval recall@3 | 100% (15/15) |
| Embedding model | all-MiniLM-L6-v2 (22M params) |
| Generation model | TinyLlama 1.1B |
| Embedding time (15 docs) | ~50ms |
| Retrieval time per query | <1ms |

The embedding model correctly retrieves the relevant document in the top 3 for every query. Some examples:

```
Q: How do I create a list in Python?
Retrieved: [Python Lists, Python Dictionaries, Python Functions]
A: You create a list with square brackets: my_list = [1, 2, 3]

Q: What does @property do?
Retrieved: [Python Decorators, Python Classes, Python Functions]
A: @property is a decorator that lets you define computed attributes...

Q: How to move a tensor to GPU?
Retrieved: [PyTorch Basics, NumPy Basics, Python Classes]
A: Use .to('cuda') to move a tensor to GPU...
```

## When This Breaks Down

This minimal approach has clear limitations:

- **Scale**: brute-force search is O(n). Past ~100k documents, use FAISS or a vector database.
- **Chunking**: we used pre-chunked documents. Real documents need splitting into overlapping chunks (typically 256-512 tokens).
- **Reranking**: the embedding model's similarity score isn't always the best relevance signal. A cross-encoder reranker (which scores query-document pairs jointly) improves precision.
- **Multi-hop**: "What is the weather in the capital of France?" requires two retrievals. Our pipeline does one.

## The Full Pipeline in 50 Lines

```python
# Embed
doc_embs = embed_texts([d["text"] for d in docs], emb_tok, emb_model)

# Retrieve
q_emb = embed_texts([question], emb_tok, emb_model)
top_idx = np.argsort((doc_embs @ q_emb.T).squeeze())[::-1][:3]

# Generate
context = "\n".join(docs[i]["text"] for i in top_idx)
answer = generate(f"Context:\n{context}\n\nQ: {question}\nA:", gen_model, gen_tok)
```

That's it. Everything else (vector databases, chunking strategies, reranking, query expansion) is optimization on top of this core loop.

## References

1. Lewis, P., et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
2. Reimers, N. & Gurevych, I. "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
3. [FAISS](https://github.com/facebookresearch/faiss): Facebook's library for efficient similarity search at scale.
4. [sentence-transformers](https://www.sbert.net/): Library for computing sentence embeddings.
5. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
