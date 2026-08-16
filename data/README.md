# Data

This project uses the **DataCo Smart Supply Chain for Big Data Analysis** dataset.

The original notebook expects `DataCoSupplyChainDataset.csv`. The dataset is not bundled in this repository because of its size/source distribution.

Place the CSV in this directory and update the notebook loading cell to:

```python
df = pd.read_csv("../data/DataCoSupplyChainDataset.csv", encoding_errors="ignore")
```

Original data shape reported by the notebook: **180,519 rows x 53 columns**.
