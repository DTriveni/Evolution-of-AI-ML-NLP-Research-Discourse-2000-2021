# How AI Research Changed Its Language, 2000–2021

**This project traces how the language of AI, machine learning and NLP research changed, using 24,677 arXiv abstracts and five text analysis methods.** It asks when the field moved from theory to application, how papers talk about limits and ethics, and how new technical terms spread.

*Group project of five for Introduction to AI and Text Analytics, MSc Data Science and AI, University of Bristol, 2026.*

**Read the [group report (PDF)](Group%20Report.pdf)** · [Triveni's individual report](Individual%20Report%20-%20Triveni%20Dhamdhere.pdf) · [Case study](https://dtriveni.github.io/projects/research-discourse-nlp/)

![Two charts. Left: application keywords rise from 2013 and pass theory keywords in 2017. Right: the share of abstracts with ethics keywords grows from 1.5% in 2000-2004 to 11.7% in 2020-2021](outputs/figures/summary_trends.png)

## Main findings

- **Theory gave way to application.** Application words such as *dataset* and *experiment* rise from 2013 and overtake theory words such as *theorem* and *framework* in 2017.
- **The field moved most in 2014.** Both TF-IDF and Sentence-BERT show the largest year-on-year shift in 2014 and the smallest in 2017. The two methods agree closely across all years (Pearson r = 0.93).
- **Ethics became visible.** The share of abstracts with words such as *bias*, *fairness* and *privacy* rose from 1.5% in 2000–2004 to 11.7% in 2020–2021.
- **Meaning often changes before frequency.** Of 36 technical terms, 13 changed meaning without becoming much more common. Counting words alone would miss them.
- **New topics joined old ones.** A map of the abstracts suggests the field expanded rather than replacing its earlier topics.

## Research questions

1. How did abstracts shift from theory to real-world application?
2. How did the description of limitations change, and did ethical concerns grow?
3. Do technical terms spread by being used more, or by changing meaning?
4. Do different text analysis methods agree on when these changes happened?

## Data

| | |
| --- | --- |
| Source | [`gfissore/arxiv-abstracts-2021`](https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021), 1,999,486 abstracts, CC0 licence |
| Categories | `cs.LG` (machine learning), `cs.CL` (NLP), `cs.AI` (artificial intelligence) |
| Cleaned corpus | About 24,800 abstracts from 1993 to 2021, of which 24,677 are from 2000 onwards |
| Abstracts per period | 261 (2000–04), 394 (2005–09), 2,935 (2010–14), 9,539 (2015–19), 11,548 (2020–21) |

Each abstract is converted to plain lowercase text, stripped of common words, and reduced to dictionary forms (*networks* becomes *network*). Abstracts with fewer than 50 remaining words are dropped. The cleaned file has six columns: `id`, `year`, `title`, `abstract` (list of words), `category` and `period`.

## Methods

| Method | Question it answers | Code |
| --- | --- | --- |
| Keyword frequency and TF-IDF | When did application language overtake theory? | [`06_thread1_focus_shift_lexical.ipynb`](notebooks/06_thread1_focus_shift_lexical.ipynb) |
| Topic models (LDA and NMF) | What themes does the field cover? | [`05_thread1_focus_shift_topics.ipynb`](notebooks/05_thread1_focus_shift_topics.ipynb) |
| Limitation framing (keywords, logistic regression) | How do papers describe failure, limits and ethics? | [`03_limitation_framing.py`](notebooks/03_limitation_framing.py) |
| Term diffusion (TF-IDF, Word2Vec, SPECTER2) | Did a term spread, change meaning, or both? | [`02_terminology_diffusion.ipynb`](notebooks/02_terminology_diffusion.ipynb) |
| Embedding geometry (Sentence-BERT, PCA, UMAP) | How far did the whole field move each year? | [`04_pca_temporal_drift.ipynb`](notebooks/04_pca_temporal_drift.ipynb) |

![Year-on-year movement of the field in TF-IDF and Sentence-BERT space. Both peak in 2014 and are lowest in 2017](outputs/figures/centroid_distance_fullspace.png)

## How terms spread

This part was built by Triveni Dhamdhere. It measures each term in three ways:

| Signal | What it captures |
| --- | --- |
| TF-IDF change | Whether the term became more common |
| Word2Vec drift | Whether the words around it changed. One model is trained per period, and the models are aligned on about 1,436 shared words with an orthogonal Procrustes rotation |
| SPECTER2 drift | Whether the abstracts that use it changed, averaged over 100 bootstrap samples |

Each signal is scaled from 0 to 1. The two drift measures are averaged, and a cut-off of 0.5 on frequency and drift gives four groups:

| Became more common | Meaning changed | Terms | Label in the notebook |
| --- | --- | ---: | --- |
| Yes | Yes | 1 | Actively diffusing |
| Yes | No | 6 | Diffused |
| No | Yes | 13 | Semantic shift only |
| No | No | 16 | Stable / peripheral |

- ***encoder*** is the only term that both spread and changed meaning. It has the highest combined score (0.66) and the highest SPECTER2 drift (0.042).
- ***pre-training*** became much more common (0.84) with almost no change in how it is used (SPECTER2 drift 0.002). Papers adopted it in a fixed form.

![Scatter plot of 36 terms by rise in frequency and change in meaning](LaTeX%20Source%20Folder/figures/terminology_diffusion_figures/fig7.png)

*This is the chart from the report. Read the groups from the marker legend, which matches the table above. The faint background labels are in the wrong quadrants. The plotting code in notebook 02 is now corrected.*

## Run it

Requires [conda](https://docs.conda.io/) and about 5 GB of free disk space.

```bash
git clone https://github.com/DTriveni/Evolution-of-AI-ML-NLP-Research-Discourse-2000-2021.git
cd Evolution-of-AI-ML-NLP-Research-Discourse-2000-2021
conda env create -f environment.yml
conda activate text_analytics

python notebooks/DataLoading.py    # downloads and cleans the corpus
pytest                             # checks the cleaning functions
jupyter lab                        # then open any notebook
```

`DataLoading.py` writes `data/processed/cleaned_dataset.parquet`, which the other files read. The notebooks can then be run in any order. Notebooks 02 and 04 and the limitation script also download embedding models, and a GPU makes notebook 02 much faster.

Notebook 05 is the exception. It uses a separate sample of 1,165 abstracts, `team38_clean_corpus.csv`, which is not in this repository, so only its saved output can be read.

## Repository guide

```text
├── Group Report.pdf
├── Individual Report - Triveni Dhamdhere.pdf
├── environment.yml                  Packages
├── src/
│   ├── 00_data_understanding.ipynb  Checks on the raw data that shaped the cleaning
│   ├── 01_data_cleaning_pipeline.ipynb   Cleaning, step by step
│   └── utils.py                     Helpers for loading one arXiv category
├── notebooks/
│   ├── DataLoading.py               Cleaning as a single script
│   ├── 01_initial_data_exploration.ipynb
│   ├── 02 to 06                     One file per method, see Methods
│   └── 07_summary_figure.py         Draws the figure at the top of this page
├── outputs/                         Figures and saved Sentence-BERT embeddings
├── tests/                           Checks for the cleaning functions
├── Project Management/              Objectives, timeline, meetings and tools
└── LaTeX Source Folder/             Report source
```

## Limitations

- **Cross-listed papers are missing.** The dataset stores a paper's categories as one string, such as `cs.CL cs.LG`, and the cleaning step matches the whole string. Only papers listed under a single category are kept: 27,894 of the 84,626 papers whose main category is in scope, before the length filter. Well-known papers such as *Attention Is All You Need* are left out.
- **The mix of fields changes.** `cs.AI` is the largest category until 2014 and `cs.CL` afterwards. Part of any trend, including the 2014 shift, may reflect this change.
- **Early periods are small.** Only 655 abstracts come from 2000–2009, so early values are noisy.
- **Keyword lists are chosen by hand** and also match inside longer words.
- **New terms are hard to measure.** SPECTER2 needs at least five abstracts in each period, so terms such as *transformer* have no early reference point.

## Differences from the report

The submitted reports are kept as they were. These values follow the code and saved outputs in this repository instead:

| Topic | Report | This repository |
| --- | --- | --- |
| Application overtakes theory | 2014–2015 | 2017 (notebook 06) |
| TF-IDF and Sentence-BERT agreement | r = 0.863, described as full-dimensional | 0.863 in two dimensions, 0.927 in the full space (notebook 04) |
| The one "actively diffusing" term | *pre-training* | *encoder*, with a combined score of 0.656 rather than 0.63. *pre-training* is one of the six diffused terms (notebook 02) |
| Abstracts with ethics words, 2020–2021 | About 13% | 11.7% |
| Abstracts with failure words, 2020–2021 | About 24% | 4.1% with the keywords in `03_limitation_framing.py` |
| Largest category in early years | `cs.CL` | `cs.AI` |

## Contributors

A team of five built this project. The authors are listed on the cover of the [group report](Group%20Report.pdf).

Triveni Dhamdhere built the term diffusion analysis, combined the team's data preparation into the shared cleaning pipeline, helped manage the project, and assembled the final report.

## Licence

The code is available under the [MIT Licence](LICENSE). The reports are university coursework and are shared for academic reference. arXiv metadata is distributed by the dataset authors under CC0.

[Portfolio](https://dtriveni.github.io) · [LinkedIn](https://www.linkedin.com/in/triveni-dhamdhere)
