# Machine Learning (22AIE213)

Lab sessions and the end-semester project for **22AIE213 Machine Learning**, B.Tech Computer Science and Engineering (AI), Amrita School of Engineering, Bangalore.

Each `Lab_Session_*` folder holds the lab handout (PDF) and my solutions (notebook and/or Python script). From Lab 4 onwards the folders include the speaker-confidence text dataset, `Conf_Text_Labels.xlsx` (student answers labelled with a confidence level from 1 to 5), which the end-semester project builds on.

## Labs

| Lab | Folder | Topic |
|---|---|---|
| 1 | `Lab_Session_1/` | Python and NumPy basics |
| 2 | `Lab_session_2/` | Loading and analysing data with pandas; timing and plots (matplotlib, seaborn) |
| 3 | `Lab_Session_3/` | Handout and notebook |
| 4 | `Lab_Session_4/` | k-NN classification, evaluation metrics (confusion matrix, precision, recall, F1, MSE, R²) and grid search |
| 5 | `Lab_Session_5/` | Handout and notebook |
| 6 | `Lab_Session_6/` | Decision trees: entropy and information gain |
| 7 | `Lab_Session_7/`, `Lab_session_7/` | Embeddings × classifiers benchmark (TF-IDF, BERT, RoBERTa × 10 classifiers). Handout in the first folder; experiments and result CSVs in the second |
| 8 | `Lab_Session_8/` | Neural-network classifier (MLP) on TF-IDF features |
| 9 | `Lab_Session_9/` | Stacking classifier, scikit-learn pipeline and LIME explanations |
| 10 | `Lab_Session_10/` | Speaker Confidence Assessment on the text dataset |

## End-semester project

`SpeakerConfidenceAI/` is the end-semester project: a web app that predicts how confident a speaker sounds from text. It also lives in its own repository: [paramesh502/SpeakerConfidenceAI](https://github.com/paramesh502/SpeakerConfidenceAI).

## Running the code

```bash
pip install numpy pandas scikit-learn matplotlib seaborn openpyxl jupyter
jupyter notebook
```

The Lab 7 experiments additionally need `transformers` and `torch` for the BERT and RoBERTa embeddings.
