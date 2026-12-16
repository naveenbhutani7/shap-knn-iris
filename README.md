# SHAP explained with one flower: step by step

Companion code for the video **"SHAP Explained with One Flower"** ([video link: to be added]).

The notebook reproduces every number in the video. It uses a k-nearest neighbours model (k = 5) on the Iris dataset and computes SHAP values **by hand**: it reveals the four measurements in all 24 orders and averages the changes. No `shap` library is needed.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naveenbhutani7/shap-knn-iris/blob/main/shap_knn_iris_step_by_step.ipynb)

| Step | What you see | Result |
|---|---|---|
| 1–2 | Iris data, KNN model, 105 training / 45 test flowers | 41 of 45 test flowers named correctly |
| 3 | Our flower: 6.1 / 2.9 / 4.7 / 1.4 cm | 5 of 5 neighbours versicolor → 100 % |
| 4 | Baseline: average of the model's answers for the 105 training flowers | 33.52 % (shown as 34 %) |
| 5 | Mixed flowers: only our petal width known | 55.24 % |
| 6 | All 24 orders → SHAP values | petal width 33.4, petal length 19.4, sepal width 9.0, sepal length 4.7 points |
| 7 | Baseline + SHAP values = answer | 33.52 + 66.48 = 100 % |
| 8 | All 45 test flowers | petals 76 % of the average SHAP value size |
| 9 | Drift of one standard deviation | petal width: 17 of 45 answers change; sepal length: 2 |
| 10 | Correlation, one-measurement models | 0.96; 42 of 45 correct with either petal measurement alone |

## Run it

- In the browser: click **Open in Colab** above (nothing to install).
- Locally: `pip install -r requirements.txt`, then open the notebook in Jupyter or VS Code.

## Setup used

Data split 70/30, stratified, `random_state=42`. Measurements standardised. SHAP values are interventional, with all 105 training flowers as background data. The explained output is the probability of the species the model names. `shap.KernelExplainer` estimates the same values when it is given the same background data (optional last cell).

## Licence

MIT (code). The Iris dataset ships with scikit-learn.
