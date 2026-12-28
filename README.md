# Predicting Longevity in Golden Retrievers

**Eugenia Gutman**  
UC Berkeley Professional Certificate in Machine Learning and Artificial Intelligence — Capstone Project

## Executive Summary

**Project overview and goals:** This project uses the Golden Retriever Lifetime Study (GRLS) to investigate whether physical activity, lifestyle, and health characteristics before age four can predict survival to age nine. Methods include exploratory data analysis (EDA), feature engineering, unsupervised learning, and supervised classification.

**Findings and conclusion:** None of the classification models outperformed the Dummy majority-class baseline. Support Vector Machine (SVM) achieved the same accuracy as the baseline (81.43%), while optimized Logistic Regression achieved 80.48%. Both the baseline and SVM classified every test observation as a survivor. Weak correlations and poor minority-class prediction suggest that the available features don't have strong predictive power in evaluated classification models. This does not establish that early life activity and lifestyle has no effect on longevity.

## Rationale

Understanding factors associated with longevity could inform future research and decisions by dog owners. Physical activity is of particular interest because it is modifiable.

## Research Questions

- Can early-life activity, lifestyle, and health features predict survival to age nine?
- Can feature engineering, including an activity index and activity-pattern clusters, capture differences in the types and intensity of exercise?
- Which classification model generalizes best to unseen observations, and does it improve upon a simple baseline?

## Data Sources and Preparation

**Dataset:** Morris Animal Foundation shared data on 3,044 dogs through the [Bette M. Morris Data Commons & Biorepository](https://datacommons.morrisanimalfoundation.org/). Seven source tables cover dog profiles, health conditions, physical examinations, lifestyles, swimming, and activity surveys.

[Data Dictionary for Final Model Data](Data_Dictionary_Capstone.md)


**Cohort and target variable:** One observation represents one dog. The cohort includes 3,007 dogs who enrolled before age four, did not have a recorded death before age four, and were born early enough to reach age ten by December 2024.

![Survival Targets](images/targets_dist.png)



| Target | Died | Survived | Unknown | Survival rate (known) |
| --- | --- | --- | --- | --- |
| no_reported_death_before_9 | 375 | 2632 | 0 | 87.5291% |
| survived_to_age_9 | 375 | 1741 | 891 | 82.2779% |
| survived_to_age_9_extended | 375 | 1820 | 812 | 82.9157% |

The extended definition adds 79 dogs withdrawn or inactivated at or after age nine without assuming that unknowns represent survivors. Late-life activity level and condition counts and weighted scores at ages 9-10 were explored as additional targets but not modeled.

**Data cleaning and preparation:** Early records were aggregated by dog. Three features with substantial missing values were dropped, as was body condition score (BCS), a possible outcome of activity and lifestyle. The resulting EDA dataset contains 3,007 rows and 76 columns before activity features are appended.

## Exploratory Data Analysis

- Most dogs reported moderate to high activity; frequent fetch and swimming were common. Primary lifestyle was predominantly companion/pet, while secondary lifestyles were more diverse.
- Survival among dogs with most early condition categories was approximately 81-83%. Endocrine conditions had a lower observed survival rate (76%), although the number of affected dogs was very small.
- Correlations between individual features and survival were weak. Age at spaying/neutering had the highest positive correlation (approximately 0.10), while sterilization before age four had the strongest negative correlation (approximately -0.10).
- Late-life condition counts and weighted scores had relatively bell-shaped distributions. Activity level was concentrated around “Moderate,” limiting its potential as a target variable.


  [EDA Readme summary](README_EDA.md)

## Methodology

**Feature engineering:** The questionnaires changed after SY2, requiring harmonization of walking, aerobic exercise, fetch, swimming, and off-leash activity. Cross-tabulations indicated reasonably consistent walking and aerobic frequencies across survey versions, but weaker alignment for aerobic pace. Approximately 69% of dogs reported as frequent fetchers through SY2 were reported to play fetch daily or more frequently in SY3+. The combined dataset contains 21,181 dog-year observations with no duplicate dog-year records.

**K-means clustering:** To capture activity patterns rather than activity level alone, six predominant activity features (walking frequency and pace, aerobic, fetch, swimming, and off-leash frequencies) were derived for each dog before age four. Features were standardized and the elbow method was used to examine inertia for one to ten clusters. Seven clusters were selected, distinguishing patterns such as frequent walkers, frequent fetchers, dogs engaged in aerobic activity, and frequent swimmers. Cluster assignments were included as categorical predictors along with average activity scores and a composite index:

**Activity Index** = Walking Frequency x Walking Pace + Aerobic Frequency + Swimming Frequency + Fetch Frequency

The index is calculated at the dog-year level and averaged per dog. It is a relative activity measure, not a medical measurement of exercise duration or energy expenditure.

**Classification:** After handling sterilization timing, dogs with missing remaining predictors or target values were excluded. Data was randomly split into training and test sets (80/20, random state 42). One-hot encoding was applied to categorical features and numerical features were scaled within a preprocessing pipeline. Models were evaluated using five-fold cross-validation and test accuracy: **DummyClassifier** (most frequent class), **KNN** (five neighbors), **Decision Tree** (default complexity), **SVM** (RBF kernel), and **Logistic Regression** (default L2 regularization).

Logistic Regression was fine-tuned using GridSearchCV. The hyperparameter grid included polynomial degree (1, 2, 3), inverse regularization strength C (0.1, 1, 10), and maximum iterations (1,000, 5,000). The best combination was degree 1, C = 0.1, and 1,000 maximum iterations.

## Model Evaluation and Results

| Model | Train accuracy | Mean CV accuracy | Test accuracy | Deaths correctly classified (of 78) |
| --- | ---: | ---: | ---: | ---: |
| Majority-class baseline | 82.90% | 82.90% | **81.43%** | 0 |
| KNN | 84.33% | 81.65% | 78.57% | 2 |
| Decision Tree | 100.00% | 72.05% | 68.57% | 13 |
| SVM | 83.91% | 82.90% | **81.43%** | 0 |
| Logistic Regression | 83.55% | 82.12% | 80.00% | 0 |
| Optimized Logistic Regression | 83.49% | 82.66% | 80.48% | 0 |

* The test set contains 342 survivors and 78 non-survivors.*

### Confusion Matrices

<table>
  <tr>
    <td align="center" width="33%"><strong>Majority-class baseline</strong><br><img src="images/base_confusion_matrix.png" width="220" alt="Majority-class baseline confusion matrix"></td>
    <td align="center" width="33%"><strong>KNN</strong><br><img src="images/nkk_confusion_matrix.png" width="220" alt="KNN confusion matrix"></td>
    <td align="center" width="33%"><strong>Decision Tree</strong><br><img src="images/tree_confusion_matrix.png" width="220" alt="Decision Tree confusion matrix"></td>
  </tr>
  <tr>
    <td align="center" width="33%"><strong>SVM</strong><br><img src="images/svm_confusion_matrix.png" width="220" alt="Support Vector Machine confusion matrix"></td>
    <td align="center" width="33%"><strong>Logistic Regression</strong><br><img src="images/logistic_regression_confusion_matrix.png" width="220" alt="Logistic Regression confusion matrix"></td>
    <td align="center" width="33%"><strong>Optimized Logistic Regression</strong><br><img src="images/optimized_logistic_regression_confusion_matrix.png" width="220" alt="Optimized Logistic Regression confusion matrix"></td>
  </tr>
</table>

*Class 0 = died before age nine; class 1 = survived to age nine.

The Decision Tree shows overfitting: 100% training accuracy did not generalize to the test data. Hyperparameter optimization improved Logistic Regression test accuracy by 0.48 percentage points, but the best model retained only first-degree features.

Accuracy alone might not be sufficient to evaluate models for this imbalanced dataset. Even the Decision Tree, which identified the most non-survivors, correctly classified only 13 of 78 (16.7% minority-class recall). No model is recommended for individual longevity prediction.

## Future Research and Development

- Evaluate minority-class recall, precision, F1 score, and balanced accuracy. Explore class weighting and classification thresholds using cross-validation.
- Investigate activity trends, feature interactions, nutrition, environmental factors, and genetics where available. Compare models with and without activity clusters and the index to assess their incremental predictive value.
- Fit all learned preprocessing steps, including cluster formation, within training folds to reduce data leakage. Investigate selection bias from complete-case analysis and unknown outcomes; consider time-to-event methods that account for censored observations.
- Explore the late-life weighted condition score as a potential regression target and validate any improved model on an independent population.

## Outline of Project

[1. Data preparation](v2%20capstone_project_part1_data_prep.ipynb) · [2. EDA](v2%20capstone_project_part2_EDA.ipynb) · [3. Activity harmonization](v2%20capstone_project_part3_activity_combined.ipynb) · [4. Activity clusters and index](v2%20capstone_project_part4_activity_clusters.ipynb) · [5. Modeling](v2%20capstone_project_part5_model.ipynb)

**Data availability:** The underlying research datasets are not included in this repository to respect applicable data access and usage requirements. Researchers interested in reproducing the analysis may request access directly from Morris Animal Foundation.


## Dataset Citations

The following Morris Animal Foundation Data Commons datasets are used in this project. All five list **Brenna Swafford, Julia Labadie, Greg Knaddison, Jack Chang, Ryan McVeigh, and Leo Kacenjar** as contributors.

- Morris Animal Foundation. (2023). *Activity and Lifestyle* (Version 25.1.0) [Data set]. Data Commons. [DOI: 10.62291/MFJM7204](https://doi.org/10.62291/MFJM7204).
- Morris Animal Foundation. (2023). *Conditions Summary* (Version 26.2.0) [Data set]. Data Commons. [DOI: 10.62291/ALSI3275](https://doi.org/10.62291/ALSI3275).
- Morris Animal Foundation. (2023). *Dog Demographics* (Version 25.2.0) [Data set]. Data Commons. [DOI: 10.62291/LTGY5422](https://doi.org/10.62291/LTGY5422).
- Morris Animal Foundation. (2024). *Physical Exam* (Version 26.1.0) [Data set]. Data Commons. [DOI: 10.62291/ZPME2054](https://doi.org/10.62291/ZPME2054).
- Morris Animal Foundation. (2023). *Malignancy and Cause of Death* (Version 1.0.0) [Data set]. Data Commons. [DOI: 10.62291/UHOF7600](https://doi.org/10.62291/UHOF7600). Listed in the data notes; not used as a separate input in the v2 classification pipeline.


