# Supply Chain Reorder Point — EDA & XAI

An end-to-end supply-chain analytics project combining **exploratory data analysis (EDA)**, **inventory optimization**, **shipping-time prediction**, **multi-class machine learning**, and **explainable AI (XAI)**. The project uses the DataCo Smart Supply Chain dataset to move from operational diagnostics to reorder-point calculations and interpretable predictive modeling.

## Business objective

Supply-chain teams need to balance product availability, inventory cost, delivery performance, and operational risk. This notebook investigates the underlying transaction and logistics data, calculates product-level inventory signals such as safety stock and reorder point, predicts shipping-time classes, and uses explainability techniques to identify the variables driving model decisions.

## Dataset

The original dataset contains **180,519 transactions and 53 columns** covering customers, products, orders, sales, discounts, profit, geography, shipping, delivery status, and risk indicators. During preprocessing, the notebook removes `Product Description` because it is entirely missing and `Order Zipcode` because most values are missing.

## Project workflow

1. Load and inspect the DataCo supply-chain dataset.
2. Audit missing values and remove unusable fields.
3. Separate numerical and categorical features and inspect cardinality.
4. Convert order and shipping dates to datetime features.
5. Perform EDA across sales, products, delivery performance, fraud, customers, and payment types.
6. Investigate numerical correlation and multicollinearity with VIF.
7. Derive inventory-optimization metrics including demand rate, lead time, safety stock, reorder point, and EOQ-related analysis.
8. Prepare features for predicting real shipping days.
9. Visualize outliers and normalize numerical features.
10. Compare multiple classification algorithms.
11. Tune Decision Tree and Random Forest candidates.
12. Use **LIME** and model feature importance for explainable AI and iterative dimensionality reduction.

## Inventory optimization / reorder point

The notebook aggregates product-level sales and shipping behavior to estimate demand and lead time. It uses the standard reorder-point concept:

```text
Reorder Point = (Average Daily Demand × Average Lead Time) + Safety Stock
```

The analysis derives `DemandRate`, `LeadTime`, demand variability, `SafetyStock`, and product-level reorder points. This converts transaction history into an actionable inventory-planning signal: **when inventory reaches the reorder point, replenishment should be triggered before expected demand exhausts available stock**.

## Exploratory analysis

The EDA examines product/category sales, profitability and loss, late deliveries, shipment modes, suspected fraud, payment methods, customer behavior, and numerical relationships. The notebook also identifies deterministic relationships among several transaction fields—for example, sales, quantity, price, discounts, totals, and profit—which is important when interpreting correlation and multicollinearity.

## Shipping-time prediction

The modeling section predicts `Days for shipping (real)` as a multi-class target. The notebook compares several algorithms, including Decision Tree, Random Forest, K-Nearest Neighbors, Gaussian Naive Bayes, Linear Discriminant Analysis, XGBoost, CatBoost, and additional ensemble approaches.

Initial model comparison reported approximately **90.3% accuracy for Decision Tree** and **90.6% for Random Forest**, substantially above several alternative models. After experimentation, the notebook proceeds with a Decision Tree because of its strong performance, lower computational complexity, and interpretability.

A Decision Tree evaluation in the notebook reports about **90% overall accuracy**, with a weighted F1-score around **0.90** across seven shipping-time classes.

## Explainable AI (XAI)

A major goal of this project is not only prediction but interpretation. The notebook uses **LIME (`LimeTabularExplainer`)** to explain individual classification decisions and combines those explanations with Decision Tree feature importance. It then performs iterative feature reduction (multiple epochs) and re-evaluates predictive performance.

This demonstrates the trade-off between dimensionality and accuracy: reduced feature sets remain useful and more interpretable, although performance declines as additional information is removed.

## Model evaluation and dimensionality reduction

| Stage | Approx. accuracy | Purpose |
|---|---:|---|
| Initial Decision Tree | 90.3% | Baseline high-performing interpretable model |
| Initial Random Forest | 90.6% | Highest initial comparison score |
| Decision Tree evaluation | 90% | Selected single-model approach |
| XAI reduction — Epoch 1 | 87% | Reduced feature set |
| XAI reduction — Epoch 2 | 88% | Refined feature subset |
| XAI reduction — Epoch 3 | 84% | Further dimensionality reduction |

The results illustrate why explainability should be evaluated alongside predictive performance rather than treating feature reduction as automatically beneficial.

## Repository structure

```text
supply-chain-reorder-point-eda-xai/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── supply-chain-reorder-point-eda-xai.ipynb
├── assets/
│   └── visualizations/
├── data/
│   └── README.md
└── source/
    └── original-kaggle-export.html
```

## Visualizations

The figures below are extracted directly from the notebook outputs so the main analytical results remain visible when browsing the repository on GitHub.

![Figure 1](assets/visualizations/figure_01_cell_37.png)
![Figure 2](assets/visualizations/figure_02_cell_68.png)
![Figure 3](assets/visualizations/figure_03_cell_90.png)
![Figure 4](assets/visualizations/figure_04_cell_96.png)
![Figure 5](assets/visualizations/figure_05_cell_100.png)
![Figure 6](assets/visualizations/figure_06_cell_108.png)
![Figure 7](assets/visualizations/figure_07_cell_114.png)
![Figure 8](assets/visualizations/figure_08_cell_118.png)

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Statsmodels, Scikit-learn, Imbalanced-learn, XGBoost, CatBoost, LIME, SciPy, and Jupyter Notebook.

## Running the project

Clone the repository, create a virtual environment, and install the dependencies:

```bash
pip install -r requirements.txt
```

Place `DataCoSupplyChainDataset.csv` inside `data/`, then update the notebook's loading path to `../data/DataCoSupplyChainDataset.csv` if necessary and launch:

```bash
jupyter notebook notebooks/supply-chain-reorder-point-eda-xai.ipynb
```

## Key takeaways

- Reorder-point analysis translates historical demand and shipping lead time into an inventory replenishment trigger.
- Delivery, profit, fraud, customer, product, and payment behavior provide important operational context before modeling.
- Multicollinearity must be interpreted carefully because several supply-chain transaction variables are mathematically related.
- Decision Trees and Random Forests were the strongest models in the notebook's initial comparison.
- LIME and feature importance make the predictive workflow more transparent and support controlled dimensionality reduction.
- Explainability introduces a measurable accuracy/complexity trade-off, which is valuable for real operational decision systems.

## Notes and limitations

This repository preserves the supplied notebook as the analytical source of truth. Some code reflects the library versions available in the original Kaggle environment and may require minor API updates when run with current package versions. The raw DataCo dataset is not redistributed here.
