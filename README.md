# IT Support Ticket Classification with NLP

End-to-end NLP pipeline to automatically categorise IT support tickets, comparing text representations (Bag of Words, TF-IDF, Sentence-BERT), unsupervised clustering and supervised classification.

## Context

During my six-month internship at **GFT Technologies** (Alicante, 2026) I built an NLP pipeline to classify IT support tickets for a banking client. The original data is confidential, so this project **replicates the same methodology on a public dataset** that is about 70 times larger, to test whether the findings hold at scale.

## Dataset

[IT Service Ticket Classification Dataset](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset) (Kaggle): **47,837 tickets** in English, labelled with **8 categories**: Hardware, HR Support, Access, Miscellaneous, Storage, Purchase, Internal Project, Administrative rights.

## Pipeline

| Notebook | Content |
|---|---|
| [01 - EDA](notebooks/01-eda.ipynb) | Data quality, class imbalance, text length |
| [02 - Embeddings](notebooks/02-embeddings.ipynb) | BOW, TF-IDF and SBERT (`all-MiniLM-L6-v2`), custom stop words, semantic search |
| [03 - Clustering](notebooks/03-clustering.ipynb) | K-Means, DBSCAN, HDBSCAN; UMAP visualisation; internal and external metrics |
| [04 - Classification](notebooks/04-classification.ipynb) | Naive Bayes, Decision Tree, Logistic Regression; error analysis |

## Key results

**Clustering (K-Means, K=8, 10,000-ticket stratified sample)**

| Embedding | ARI | NMI | Largest cluster |
|---|---|---|---|
| BOW | 0.022 | 0.105 | 84.1% |
| TF-IDF | 0.055 | 0.228 | 71.0% |
| **SBERT** | **0.108** | 0.221 | **21.4%** |

**Classification (stratified 80/20 split)**

| Model | Accuracy | Macro F1 |
|---|---|---|
| **TF-IDF + Logistic Regression** | **0.843** | **0.847** |
| SBERT + Logistic Regression | 0.773 | 0.770 |
| TF-IDF + Decision Tree | 0.766 | 0.772 |
| BOW + Naive Bayes | 0.768 | 0.765 |
| TF-IDF + Naive Bayes | 0.753 | 0.719 |

## Key findings

- **The best representation depends on the task.** SBERT wins for clustering (balanced, interpretable clusters), while TF-IDF wins for supervised classification: with 38k labelled examples, specific domain keywords matter more than generic sentence semantics.
- **BOW collapses into one giant cluster** (84% of tickets), reproducing the result of my internship.
- **SBERT clusters follow the type of request, not the department**: e.g. new employees (*HR Support*) and new project codes (*Internal Project*) end up together as "creation requests".
- **Internal metrics are not enough**: silhouette stays below 0.07 for every method, so external metrics and cluster balance were essential.
- **Data quality is the main bottleneck.** *Hardware* acts as a default label that attracts errors from every class, and error analysis shows that many "misclassifications" are actually labelling errors (e.g. a travel request labelled as Hardware). As in my internship, building a relabelled **golden dataset** would likely help more than a more complex model.

## How to run

The notebooks were developed on **Kaggle Notebooks** (notebook 02 uses a free T4 GPU for SBERT). Add the dataset above as input and run the notebooks in order; notebooks 03 and 04 use the embeddings saved by notebook 02.

## Tech stack

Python · pandas · scikit-learn · sentence-transformers · UMAP · matplotlib

## Author

**Alessia Fella** · AI Specialist · [LinkedIn](https://www.linkedin.com/in/alessia-fella-10a0652b6/)
