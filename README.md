# Machine Learning–Based Food Recommendation System

Repository: https://github.com/aishaatharrao11-gif/food-recommendation-system
Notebook: [ML_PROJECT.ipynb](ML_PROJECT.ipynb)
Evaluation Matrix CSV: [final_evaluation_matrix.csv](final_evaluation_matrix.csv)

## 1. Problem Statement
Users often face decision fatigue when trying to pick meals that simultaneously satisfy taste preferences, dietary restrictions, budget limits, and ingredients already in their pantry.

## 2. Proposed Solution & Approach
A hybrid recommendation pipeline that enforces hard constraints first (`diet` and `estimated_price <= max_budget`), then ranks top-K matches using **K-Nearest Neighbors (cosine distance)**, calculates pantry ingredient coverage, and surfaces similar alternative dishes via full-catalog cosine similarity.

## 3. Tools, Technologies & Libraries
- **Environment & Storage:** Google Colab, Google Drive
- **Language & ML Stack:** Python, `pandas`, `numpy`, `scikit-learn`, `matplotlib`
- **Interactive UI:** Gradio
- **Version Control:** Git, GitHub

## 4. Dataset & Machine Learning Techniques
- **Dataset:** *Food.com Recipes and Interactions* (Kaggle) — `RAW_recipes.csv`, `PP_recipes.csv`, and `ingr_map.pkl`
- **Feature Engineering:** Rule-based proxy tags (`diet`, `taste_tags`, `estimated_price`) combined via `ColumnTransformer` (`MinMaxScaler`, `OneHotEncoder`, `TfidfVectorizer`)
- **Retrieval & Ranking:** `NearestNeighbors(metric="cosine")` and `cosine_similarity`

## 5. Key Implementation Steps
1. Idempotent Google Drive mount and zip extraction (`ensure_food_data()`) with member-name verification.
2. Recipe loading, deduplication, schema normalization, and proxy feature creation.
3. Hybrid `recommend_meals()` engine plus persona runs and `run_tests()` edge-case checks.
4. 10-metric evaluation matrix exported to `final_evaluation_matrix.csv`.
5. Optional Gradio interface for interactive demos.

## 6. Challenges Encountered & Resolutions
- **Colab Runtime Resets & `FileNotFoundError`:** Fixed by caching/verifying extracted dataset files and avoiding blind `zips[0]` selection.
- **Out-of-Order Cell Execution (`NameError` / `RuntimeError`):** Resolved by running the pipeline cells sequentially before exporting/downloading `final_evaluation_matrix.csv`.
- **Legacy `ingr_map.pkl` Variations:** Guarded with a `try/except` fallback so preprocessing still completes.

## 7. Results, Screenshots & Lessons Learned
- **Evaluation Matrix File:** [final_evaluation_matrix.csv](final_evaluation_matrix.csv)
- **Summary (`MEAN / OVERALL`):** Paste your exact values from `final_evaluation_matrix.csv` (`budget_ok`, `diet_ok`, `precision@k`, `recall@k`, `f1@k`, `taste_hit@k`, `avg_pantry`, `diversity`, `latency_ms`, `edge_case_pass_rate`).

![Price and Similarity Plots](price-and-similarity-plots.png)
![Evaluation Matrix](Evaluation%20matrics.png)
![Scenario Outputs](Scenario-outputs.png)
![Gradio UI](gradio-ui.png)

**Lessons Learned:** Offline Precision@K, Recall@K, and F1@K depend directly on how relevance rules are defined without live user click logs, and persistent Drive/repo checkpoints prevent lost work across session resets.

## 8. GitHub Repository
https://github.com/aishaatharrao11-gif/food-recommendation-system
