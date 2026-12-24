import os

import pandas as pd
import numpy as np
from mock_llm import hash_embed

KB_PATH = os.path.join("data", "kb_articles.csv")

STRATEGIES = ["article", "window"]
WINDOW_WORDS = 20     # words per window chunk
WINDOW_STEP = 10      # a new window starts every 10 words, so neighbouring windows overlap by 10
WINDOW_TAIL = 10      # windows start at every multiple of 10 below len(words) - 10
QUESTIONS_PATH = os.path.join("data", "kb_questions.csv")


# ================================================================ Task 1: chunk the knowledge base

def load_articles(path=KB_PATH):
   
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def window_starts(n_words, size=WINDOW_WORDS, step=WINDOW_STEP, tail=WINDOW_TAIL):
  
    return list(range(0, n_words - tail, step))


def build_chunks(strategy, articles=None):

    if articles is None:
        articles = load_articles()
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; use one of {STRATEGIES}")

    chunks = []
    for article_id, text in zip(articles["article_id"], articles["text"]):
        if strategy == "article":
            pieces = [text]
        else:
            words = text.split()
            pieces = [" ".join(words[start:start + WINDOW_WORDS]) for start in window_starts(len(words))]
        for piece in pieces:
            chunks.append({"chunk_id": len(chunks), "article_id": article_id, "text": piece})
    return chunks


# ================================================================ run

def load_questions(path = QUESTIONS_PATH):
    return pd.read_csv(path,dtype= str , keep_default_na=False)

def build_store(strategy,articles=None):
    chunks = build_chunks(strategy,articles)
    matrix = np.vstack([ hash_embed(chunk["text"]) for chunk in chunks ])
    return {
        "strategy" : strategy,
        "chunks": chunks,
        "matrix" : matrix
    }

def rank(store,question):
    sims  = store["matrix"] @ hash_embed(question)
    order = np.argsort(-sims,kind='stable')
    return order,sims

def top_chunks(store,question,k=3):
    order,sims = rank(store,question)  
    best  = order[:k]
    return [store["chunks"][i] for i in best],[float(sims[i]) for i in best] 

def hit_at_1(store, questions):
   
    answerable = questions[questions["gold_article_id"] != ""]
    hits = 0
    for question, gold in zip(answerable["question"], answerable["gold_article_id"]):
        order, _sims = rank(store, question)
        hits += store["chunks"][order[0]]["article_id"] == gold
    return hits, len(answerable)

def main():
    articles = load_articles()

    # Task 1: chunk the knowledge base two ways
    for strategy in STRATEGIES:
        chunks = build_chunks(strategy, articles)
        per_article = pd.Series([c["article_id"] for c in chunks]).value_counts().sort_index()
        print(f"{strategy}: {len(chunks)} chunks "
              f"({per_article.min()} to {per_article.max()} per article)")
        first = chunks[0]
        print(f"  first chunk [{first['article_id']}]: {first['text']}")

    # Tasks 2 
    questions = load_questions()
    stores = {strategy : build_store(strategy, articles) for startegy in STRATEGIES}
    example = questions["question"].iloc[15]

    for strategy , store in stores.items():
        chunks , sims = top_chunks(store,example, k=3)
        for chunk, sim in zip(chunks, sims):
            print(f"  {strategy:7s} [{chunk['article_id']}] similarity {sim:.3f}: {chunk['text'][:70]}...")
        for strategy, store in stores.items():
            hits, n = hit_at_1(store, questions)
            print(f"hit@1 {strategy}: {hits} of {n} answerable questions ({hits / n:.4f})")    

    


    print(f"example question: {example}")

if __name__ == "__main__":
    main()