# Multitask Transformer Models for Demographic and Industry Profiling on Long-Form Blog Texts

Multitask transformers that jointly predict an author's gender, age group, and industry from long-form blog posts, comparing four ways of handling long documents (truncation, extended context, summarization, chunking).

**Status:** published in *Transactions on Machine Learning Research (TMLR)*.

## Dataset

Cleaned version of the [Blog Authorship Corpus](https://www.kaggle.com/datasets/rtatman/blog-authorship-corpus) — [cleaned dataset](https://www.kaggle.com/datasets/bintuulugbek/cleaned-blog-authorship-corpus) · [preprocessing code](https://www.kaggle.com/code/bintuulugbek/blogtext-preprocessing) — author-level 85/15 split (no author leaks across splits).

<img src="images/dataset_stats.png" alt="Dataset and label distribution statistics" width="65%">

<img src="images/preprocessing_pipeline.png" alt="Preprocessing pipeline" width="65%">

## Architecture

Shared encoder (RoBERTa-base / DeBERTa-v3-base) + three task heads, trained jointly. Four variants differ only in how the input document is constructed.

<img src="images/architecture.png" alt="Multitask model architecture and input variants" width="65%">

## Results

<img src="images/results_table.png" alt="Results: single-task baselines vs multitask variants" width="65%">

Best config — **DeBERTa-500** — composite F1 **0.75** (gender 0.86, age 0.83, industry 0.55). Gender/age hold up under summarization and chunking; industry doesn't (drops to 0.24 macro-F1 when chunked vs. 0.55 with full 500-token context) — professional cues are more spread out across a document than demographic ones.

<img src="images/umap_projections.png" alt="UMAP projections of learned embeddings by gender, age, industry" width="65%">

## Repo

- [`mtap_demographics.pdf`](mtap_demographics.pdf) — full paper
- [`mtap_debert.ipynb`](mtap_debert.ipynb) — multitask model + training (RoBERTa-192 / DeBERTa-500 / DeBERTa-Summary variants)
- [`chunking.ipynb`](chunking.ipynb) — DeBERTa-Chunked variant: sliding-window input, mean-pooled fusion, resumable training
- [`summarize-bart-large-cnn (3).ipynb`](<summarize-bart-large-cnn (3).ipynb>), [`summarize-cnn.ipynb`](summarize-cnn.ipynb) — BART summarization for the DeBERTa-Summary variant
