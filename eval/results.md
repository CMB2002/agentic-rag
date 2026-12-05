Embedder: `st:all-MiniLM-L6-v2` · Reasoner: `offline` · Questions: 40

| Pipeline | recall@5 | full_recall@5 | mrr | ndcg@5 | answer_acc | retries |
|---|---|---|---|---|---|---|
| bm25 | 0.975 | 0.950 | 0.896 | 0.906 | 0.850 | 0 |
| dense | 0.938 | 0.900 | 0.900 | 0.897 | 0.850 | 0 |
| hybrid | 0.963 | 0.950 | 0.925 | 0.930 | 0.825 | 0 |
| hybrid+mmr | 0.975 | 0.950 | 0.922 | 0.929 | 0.825 | 0 |
| hybrid+mmr+router | 0.988 | 0.975 | 0.934 | 0.944 | 0.850 | 0 |
| agentic (full) | 0.988 | 0.975 | 0.934 | 0.944 | 0.850 | 4 |

**By question type** (answer accuracy / full recall@5)

| Pipeline | code (3) | lexical (9) | multi_hop (9) | paraphrase (19) |
|---|---|---|---|---|
| bm25 | 1.00 / 1.00 | 1.00 / 1.00 | 0.56 / 0.89 | 0.89 / 0.95 |
| dense | 1.00 / 1.00 | 1.00 / 1.00 | 0.56 / 0.78 | 0.89 / 0.89 |
| hybrid | 1.00 / 1.00 | 1.00 / 1.00 | 0.56 / 0.89 | 0.84 / 0.95 |
| hybrid+mmr | 1.00 / 1.00 | 1.00 / 1.00 | 0.56 / 0.89 | 0.84 / 0.95 |
| hybrid+mmr+router | 1.00 / 1.00 | 1.00 / 1.00 | 0.67 / 1.00 | 0.84 / 0.95 |
| agentic (full) | 1.00 / 1.00 | 1.00 / 1.00 | 0.67 / 1.00 | 0.84 / 0.95 |

**Full agentic pipeline vs dense-only RAG**

- ndcg@5: +5% vs dense-only baseline
- full_recall@5: +8% vs dense-only baseline
- answer_acc: +0% vs dense-only baseline
