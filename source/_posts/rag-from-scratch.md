---
published: false
title: "RAG from Scratch: A Retrieval Pipeline Without a Framework"
date: 2025-12-22
tags:
  - machine-learning
  - llm
  - rag
  - pytorch
categories:
  - Machine Learning
---

When a RAG system gives a wrong answer, the first question is always the same: which passages did the model actually see? Frameworks like LangChain and LlamaIndex make that question harder to answer, because the retrieval, the prompt assembly and the generation all happen inside someone else's code. I wanted to see every step, so I built a small version myself: 15 documentation snippets, an embedding model, one matrix multiplication for search, and TinyLlama to write the answer.

<!-- more -->

![RAG pipeline: query, embed, retrieve, augment, generate](/images/rag/rag-pipeline.png)

## Where the documents go

A language model only knows what was in its training data. Ask it about your internal docs, your notes, or anything newer than its training cutoff and it might refuse, guess, or confidently make something up. Retrieval-augmented generation ([Lewis et al., 2020](https://arxiv.org/abs/2005.11401)) adds one step before generation: search a document collection for passages related to the question and paste them into the prompt. The model's weights don't change. It just gets to read before it answers.

That leaves three pieces to build. An embedding model turns text into vectors so that "how do I move a tensor to the GPU" lands near the passage about `.to('cuda')`. A search step finds the nearest passages to the question. And a prompt template hands those passages to the generator. I used PyTorch and Hugging Face Transformers for the two models and NumPy for everything else. No RAG framework and no vector database.

## Turning 15 documents into a matrix

My corpus was 15 short snippets of Python-ecosystem documentation: lists, dictionaries, decorators, classes, NumPy and PyTorch basics, and so on. Each one was already short, so I skipped chunking and embedded each document whole.

For embeddings I used `all-MiniLM-L6-v2`, a 22M-parameter sentence-transformer ([Reimers & Gurevych, 2019](https://arxiv.org/abs/1908.10084)) trained so that sentences with similar meaning get similar vectors. It's small, fast on a CPU, and produces 384-dimensional vectors. The model outputs one vector per token, so we pool them into one vector per text:

```python
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

emb_name = "sentence-transformers/all-MiniLM-L6-v2"
emb_tok = AutoTokenizer.from_pretrained(emb_name)
emb_model = AutoModel.from_pretrained(emb_name).eval()

@torch.no_grad()
def embed_texts(texts):
    enc = emb_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    out = emb_model(**enc).last_hidden_state              # [batch, tokens, 384]
    mask = enc["attention_mask"].unsqueeze(-1).float()     # [batch, tokens, 1]
    pooled = (out * mask).sum(1) / mask.sum(1)             # mean over real tokens only
    pooled = torch.nn.functional.normalize(pooled, dim=-1) # unit length
    return pooled.numpy()
```

Two details. The mask matters because a batch is padded to its longest text, and averaging in the padding vectors would make short documents drift toward each other. And I normalize to unit length once, here, so every later similarity is a plain dot product. The `max_length=256` is the model's default truncation limit; longer text is silently cut, which is one reason real documents need chunking.

The index is then just the stacked document vectors:

```python
doc_embs = embed_texts([d["text"] for d in docs])   # shape (15, 384)
```

Each row is one document. At 4 bytes per float, the whole index is $15 \times 384 \times 4 = 23{,}040$ bytes, about 23 KB. Even 10,000 documents would be about 15 MB, which fits comfortably in memory.

## Finding the closest three passages

With unit-length vectors, cosine similarity is a dot product, and scoring every document at once is a matrix-vector product:

```python
def retrieve(question, k=3):
    q = embed_texts([question])[0]        # (384,)
    scores = doc_embs @ q                 # (15,) cosine similarities
    top = np.argsort(-scores)[:k]
    return top, scores[top]
```

This is exact brute-force search: every query is compared against every document. The cost is one pass over the $n \times d$ matrix plus a sort, which for 15 documents is nothing. Approximate nearest-neighbor libraries like [FAISS](https://github.com/facebookresearch/faiss) trade a little accuracy for speed when the collection gets large, but where that line falls depends on your hardware, query volume and latency budget, not on a fixed document count. FAISS also does exact search if you just want a faster matrix multiply.

Normalizing once and searching with the same function everywhere matters more than it sounds. Mean-pooled vectors aren't unit length, and an unnormalized dot product favors documents whose vectors happen to be long. Mixing the two in one codebase can give you two different rankings for the same query.

## What TinyLlama actually sees

The retrieved passages get pasted into a prompt template. This is the entire "augmented" part:

```python
from transformers import AutoModelForCausalLM

gen_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
gen_tok = AutoTokenizer.from_pretrained(gen_name)
gen_model = AutoModelForCausalLM.from_pretrained(gen_name).eval()

@torch.no_grad()
def answer(question, k=3):
    top, scores = retrieve(question, k)
    context = "\n\n".join(f"[{docs[i]['title']}]: {docs[i]['text']}" for i in top)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    inputs = gen_tok(prompt, return_tensors="pt")
    out = gen_model.generate(**inputs, max_new_tokens=128, do_sample=False)
    text = gen_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text, [docs[i]["title"] for i in top], scores
```

The function returns the retrieved titles and scores along with the answer, so when something goes wrong you can see whether retrieval or generation is to blame. Two of the queries I tried:

```
Q: What does @property do?
Retrieved: [Python Decorators, Python Classes, Python Functions]
A: @property is a decorator that lets you define computed attributes...

Q: How to move a tensor to GPU?
Retrieved: [PyTorch Basics, NumPy Basics, Python Classes]
A: Use .to('cuda') to move a tensor to GPU...
```

The right passage is ranked first in both, and the runners-up are related but less useful, which is what you'd expect from embeddings: "decorator" and "class" are close in meaning to `@property`.

## Did retrieval work?

| Metric | Value |
|--------|-------|
| Retrieval recall@3 | 100% (15/15) |
| Embedding model | all-MiniLM-L6-v2 (22M params) |
| Generation model | TinyLlama 1.1B |
| Embedding time (15 docs) | ~50ms |
| Retrieval time per query | <1ms |

For every one of the 15 queries, the relevant document appeared in the top 3. If each query has exactly one relevant document, recall@3 and hit rate@3 are the same thing; if a query had several, finding one of them wouldn't mean 100% recall, so it's worth writing down the relevance labels. When you time this yourself, measure the search step and the query embedding separately, since the embedding dominates.

What this table does not tell you is whether RAG helped TinyLlama answer. Every question here is common Python knowledge, and a 1.1B chat model can probably answer "what does `@property` do" without reading anything. To see retrieval change an answer, you need a question the model can't know: a fictional internal API, a config flag from your own project. Then you compare the closed-book answer, with no context, against the RAG answer. I didn't run that comparison here, so these results show that retrieval found the right passages, not that the answers depended on them.

## When the wrong passage wins

Two things break first as you move past a toy corpus.

The first is chunking. Real documents are longer than 256 tokens, so you have to split them, usually into overlapping windows. Split badly and the answer straddles two chunks, neither of which scores highest on its own. Every retrieval bug I'd look for starts with "what exactly was in the chunk?"

The second is ranking quality. Embedding similarity measures topical closeness, which isn't the same as answering the question. A passage that mentions `@property` in passing can outrank the one that explains it. A cross-encoder reranker, which reads the query and passage together, usually ranks better, at the cost of extra latency. It can only reorder what retrieval found, though; it can't recover a passage that never made the top-k.

Either way, the debugging move is the same one this small pipeline makes easy: print the retrieved passages and their scores before you look at the answer.

## What's next

The whole document index here fits in about 23 KB. The language model reading it takes gigabytes, even a small one like TinyLlama. In the next post I look at [how LLM quantization works](/2026/01/05/quantization-making-small-models-smaller/) and what we give up by storing those weights in fewer bits.

## References

1. Lewis, P., et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
2. Reimers, N. & Gurevych, I. "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
3. [sentence-transformers](https://www.sbert.net/): library and model hub for sentence embeddings.
4. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
