# Predicting Fraudulent Job Postings

This project explores whether information in a job advertisement can help distinguish fraudulent postings from legitimate ones. It uses exploratory data analysis (EDA) and several machine-learning classifiers on the [Real or Fake Job Posting dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).

The project is an educational notebook, not a deployed fraud-detection service. Its reported scores are experiments on sampled data and should not be treated as expected performance on real job listings.

## Project files

| File | Description |
|---|---|
| [`Predicting_Fraudulent_jobs.ipynb`](Predicting_Fraudulent_jobs.ipynb) | Main notebook with data exploration, preprocessing, model training, and evaluation. |
| [`Data/fake_job_postings.csv`](Data/fake_job_postings.csv) | Dataset used by the notebook. |
| [`explain.md`](explain.md) | Detailed guide to the notebook's implementation, results, and limitations. |

## Dataset

The CSV contains 17,880 job postings and 18 columns. The `fraudulent` column is the target:

- `0` — legitimate posting
- `1` — fraudulent posting

Only 866 postings (about 4.8%) are labeled fraudulent, so the original dataset is strongly imbalanced. The data includes job text (such as title, description, requirements, and benefits) as well as fields like location, employment type, education, and company-logo presence.

## What the notebook does

1. **Explores the data:** examines missing values, class balance, locations, job categories, company logos, and posting text.
2. **Prepares text and metadata:** combines five text fields, cleans and stems the words, and creates up to 100 TF-IDF text features. Selected categorical fields are label-encoded.
3. **Trains classifiers:** compares Logistic Regression, Random Forest, a linear Support Vector Classifier, and Multinomial Naive Bayes using text and metadata. It also runs a separate metadata-only K-Nearest Neighbors (KNN) experiment.
4. **Evaluates predictions:** reports classification metrics and displays plots such as confusion matrices.

## Results

The notebook first evaluates Logistic Regression on the original, imbalanced data. Although its accuracy is about 96%, it finds only 20% of fraudulent postings (fraud-class recall). This illustrates why accuracy alone is not a useful measure when the classes are uneven.

The subsequent text-and-metadata experiments use a balanced sample created by keeping all 866 fraudulent examples and randomly sampling 866 legitimate ones. The saved notebook results include:

| Experiment | Accuracy | Fraud precision | Fraud recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Logistic Regression, balanced sample | 78% | 79% | 77% | 78% |
| Random Forest, entropy | 89% | 90% | 89% | 89% |
| Random Forest, Gini | 89.6% | 91% | 89% | 90% |
| Linear SVC | 79% | 78% | 83% | 80% |
| Multinomial Naive Bayes | 67% | 69% | 67% | 68% |
| KNN, metadata only* | 81% | 78% | 78% | 78% |

*The KNN result comes from a separate experiment with different feature preparation, row filtering, and an 80/20 split. It is not a directly comparable model-to-model result.*

Random Forest with Gini had the strongest reported result among these notebook experiments. However, the balanced test sample does not reflect the real dataset's low fraud rate, and preprocessing is fitted before the train/test split. These choices can make the results optimistic or otherwise unrepresentative of real-world performance. Treat the scores as exploratory, not as evidence that the model is ready for use.

## Run the notebook locally

The notebook was developed in Google Colab and includes a Google Drive setup cell. The CSV is expected at `Data/fake_job_postings.csv`; download it from the [Kaggle dataset page](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) if it is not present in your local copy.

1. Install Python and create/activate a virtual environment (optional but recommended):

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the notebook dependencies:

   ```powershell
   python -m pip install numpy pandas matplotlib seaborn plotly scikit-learn nltk imbalanced-learn joblib jupyter
   ```

3. In the notebook, skip the Google Drive mount and directory-change cell. Update both CSV-loading cells to use the included file:

   ```python
   df = pd.read_csv("Data/fake_job_postings.csv")
   ```

   Use the same path for the `df_KNN` CSV-loading cell.

4. Start Jupyter from the repository root and open `Predicting_Fraudulent_jobs.ipynb`:

   ```powershell
   jupyter notebook
   ```

5. Restart the kernel and run the notebook from top to bottom. Later cells reuse variables created earlier, so running individual cells out of order may use missing or stale data.

The notebook downloads NLTK's English stopwords when its setup cell runs. If needed, download them in advance:

```powershell
python -m nltk.downloader stopwords
```

## Limitations and next steps

- The dataset is highly imbalanced, while most reported models are evaluated on a balanced sample. Their scores do not represent performance at the original fraud prevalence.
- TF-IDF and categorical encoders are fitted before the train/test split, allowing information from the test set to influence preprocessing.
- The notebook does not report cross-validation or evaluation on an independent, naturally imbalanced holdout set.
- The EDA includes counts that should not be interpreted as category-level fraud rates. Some keyword findings also combine fraudulent and legitimate postings.
- No trained model or preprocessing pipeline is saved, and there is no prediction interface or deployment setup.

For a stronger follow-up, split the data before fitting preprocessing, evaluate on a naturally distributed holdout set, report fraud precision and recall alongside accuracy, and package the preprocessing and classifier together in a reproducible pipeline.

## Further reading

The project also has a [Medium write-up](https://faiziali.medium.com/predicting-fraudulent-job-postings-af0056251533). For implementation details and a fuller discussion of the results, see [`explain.md`](explain.md).
