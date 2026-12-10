# Data-Driven Job Market Analytics

![Project banner](images/project_banner.png)

A job market intelligence system built on about 9,900 real job postings. It cleans and explores the postings and engineers features from their text, location, company and timing. It then trains a model that classifies a posting into one of **23 job categories**. The final model is a voting ensemble with **65.0% accuracy**, against an 11.4% baseline. It is deployed as a **Streamlit app**.

**Skills shown:** data cleaning and JSON parsing · EDA · feature engineering (text, geographic, temporal, interaction) · TF-IDF · multi-class classification · class-imbalance handling · hyperparameter tuning · ensembles · Streamlit deployment

---

## Business problem

Information about skill demand, pay and where the jobs are is scattered across thousands of postings. That makes it hard for three groups to act:

- **Job seekers** choosing what to learn and where to apply
- **HR teams** benchmarking roles and salaries against competitors
- **Educators** keeping curricula in line with what employers want

This project turns raw postings into structured insight and automates job categorisation for recruiters.

**Success criteria:** job category classification well above baseline, plus clear and practical market insights.

## Data

- **Source:** [Techsalerator Job Openings Data](https://www.kaggle.com/datasets/techsalerator/job-posting-data-in-kenya) on Kaggle
- **Size:** 9,919 postings × 21 columns, collected February to September 2024
- **Coverage:** the Kaggle listing is titled *Kenya*, but the postings span 64 countries. They are led by the United States (2,450), India (1,456) and Germany (969). No Kenyan postings are present.
- **Key fields:** job title, description, location (JSON), seniority, category, salary (JSON), contract type, O*NET occupation codes

**Data quality:** `Ticker` was 100% empty and was dropped. `Category` was 94% empty. Location and salary were nested JSON that needed parsing. Salary was sparse. Core fields (title, description, seniority) were 95–100% complete.

**Cleaning steps:** drop empty columns → parse JSON location and salary → handle missing values → convert dates → standardise categories and text → create base features.

## Exploratory analysis

![Countries and continents](images/countries_and_continents.png)

- **Geography:** Europe (33%), North America (32%) and Asia (26%) make up over 90% of postings. The US is the largest single country.
- **Roles:** engineering, management and internships are the most common categories. 1,650 postings have no category.
- **Seniority:** 80% of postings are for individual contributors. Director and executive roles are under 2%.
- **Timing:** postings peak midweek (Wednesday) and drop sharply at weekends. The median posting stays live for 27 days.

![Top job categories](images/top_categories.png)

| Seniority mix | Average salary by seniority |
|---|---|
| ![Seniority](images/seniority.png) | ![Salary by seniority](images/salary_by_seniority.png) |

## Feature engineering

17 model features, built in five groups:

| Group | Examples |
|---|---|
| Text | description word and character counts, requirement and education keywords, TF-IDF (100 terms) |
| Geographic | grouped country and region indicators, `is_us` |
| Company | posting frequency and company size (avoids high-cardinality encoding) |
| Temporal | quarter, weekday or weekend, posting duration |
| Interaction | `seniority_company_interaction`, `technical_us_interaction`, `desc_length_category_interaction` |

## Modelling

The main task is classifying each posting into 23 job categories, using 7,845 training samples.

| Model | Test accuracy |
|---|---|
| Dummy (stratified) baseline | 11.4% |
| Logistic Regression (one-vs-rest) | 54.5% |
| Random Forest | 58.9% |
| XGBoost | 60.0% |
| XGBoost, tuned with class weights and TF-IDF | 64.1% |
| **Voting ensemble (final)** | **65.0%** |

These steps helped: inverse-frequency class weights, richer text features, interaction features and randomised hyperparameter search (`max_depth=8`, `n_estimators=300`, `learning_rate=0.2`). Stacking hurt accuracy (43.5%) and was dropped. Five-fold cross-validation on the tuned XGBoost gave 63.9% ± 0.8%, so performance is stable.

![Model comparison](images/model_comparison.png)

**Most important features:** seniority level, number of categories, technical-category flag, description length and US location.

![Feature importance](images/feature_importance.png)

## Deployment: Streamlit app

A user enters a job title and description, and optionally skills and years of experience. The app returns:
- the predicted job category, with the top five ranked by confidence
- an estimated seniority level
- the category distribution, for context

```bash
pip install -r requirements.txt
cd app
streamlit run job_predictor_app.py
```

## Repository structure

```
├── app/
│   ├── job_predictor_app.py        # Streamlit job category predictor
│   ├── job_market_predictor.py     # Streamlit market insights app
│   └── ensemble_predictions.csv    # ensemble outputs the app calibrates against
├── data/
│   ├── raw/Job_Posting_data.csv
│   └── processed/Job_Posting_cleaned.csv
├── images/                         # charts used in this README
├── models/
│   └── job_category_classifier_final.pkl
├── notebooks/
│   └── Job_Postings_Project.ipynb  # full CRISP-DM workflow
├── reports/
│   └── Job_Postings_Project.pdf    # notebook export
├── requirements.txt
└── LICENSE
```

To re-run the notebook, open it from the `notebooks/` folder. Its paths are relative to that folder.

## Limitations and next steps

- At 65%, the model is useful for triage but not for fully automatic labelling. Some categories overlap heavily, such as engineering and software development.
- Salary data is sparse, so salary benchmarking is indicative only.
- 17% of postings have no category, which limits what the model can learn.
- **Next:** transformer-based text embeddings in place of TF-IDF, multi-label classification for postings with several categories, and salary prediction once more salary data is available.

## Author

**Doreen Wathimu Gitari**, Data Analyst · [GitHub](https://github.com/Love-Reen)
