# SHAP (Shapley values) explained with one flower: step by step

Companion code for the video **[SHAP Explained with One Flower: Which Variable Contributes Most? | Shapley Values, Explainable AI](https://youtu.be/vLHYFm_UZBw)**.

SHAP values are Shapley values from game theory: each measurement gets its average contribution over all orders in which the measurements can be revealed.

The notebook reproduces every number in the video. It uses a k-nearest neighbours model (k = 5) on the Iris dataset and computes SHAP values **by hand**: it reveals the four measurements in all 24 orders and averages the changes. No `shap` library is needed.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naveenbhutani7/shap-knn-iris/blob/main/shap_knn_iris_step_by_step.ipynb)

| Step | What you see | Result |
|---|---|---|
| 1–2 | Iris data, KNN model, 105 training / 45 test flowers | 41 of 45 test flowers named correctly |
| 3 | Our flower (test flower 12): 6.7 / 2.5 / 5.8 / 1.8 cm | 4 of 5 neighbours virginica → 80 % |
| 4 | Baseline: average of the model's answers for the 105 training flowers | 33.14 % (shown as 33 %) |
| 5 | Mixed flowers: one training flower with our petal width, then all 105 | 80 % for the first one; average 42.67 % (shown as 43 %) |
| 6 | Two petal measurements in both orders | width first +10 then +37; length first +9 then +38; both end at 80 % |
| 6 | All 24 orders → SHAP values | petal length 26.5, petal width 25.4, sepal length 0.7, sepal width −5.8 points |
| 7 | Baseline + SHAP values = answer | 33.14 + 46.86 = 80 % |
| 8 | All 45 test flowers | petals 76 % of the average SHAP value size |
| 9 | Simulated 30 days, one measurement drifts by about 0.8 cm | petal width: accuracy 90 % → 72 %; sepal length: no fall |
| 10 | Correlation, one-measurement models | 0.96; 42 of 45 correct with either petal measurement alone |
| 10 | Mixed flowers that cannot exist | 35 of 105 have a setosa petal length with our petal width |

## Run it

- In the browser: click **Open in Colab** above (nothing to install).
- Locally: `pip install -r requirements.txt`, then open the notebook in Jupyter or VS Code.

## Setup used

Data split 70/30, stratified, `random_state=42`. Measurements standardised. SHAP values are interventional, with all 105 training flowers as background data. The explained output is the probability of the species the model names. `shap.KernelExplainer` estimates the same values when it is given the same background data (optional last cell).

## Licence

MIT (code). The Iris dataset ships with scikit-learn.
