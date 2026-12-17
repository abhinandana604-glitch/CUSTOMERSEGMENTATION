# Customer Segmentation

An intermediate unsupervised machine learning project in Python. It groups customers with similar income and spending behaviour using **K-Means clustering**, so a business can plan better offers and marketing.

**Live page:** enable GitHub Pages (Settings > Pages > Deploy from branch > `main` > `/docs`) and open `https://<your-username>.github.io/customer-segmentation/`

## What it covers
Data preparation, feature scaling (StandardScaler), elbow method, silhouette score, K-Means, PCA visualisation, cluster interpretation, and limitations.

## Project structure
```
customer-segmentation/
├── data/
│   ├── customer_data.csv          # Customer dataset (self-created, Mall Customers style)
│   └── segmented_customers.csv    # Dataset with cluster labels added
├── notebooks/
│   └── customer_segmentation.ipynb  # Exploration, clustering, interpretation
├── src/
│   ├── make_data.py               # Creates the sample dataset
│   ├── preprocess.py              # Cleaning and scaling
│   └── cluster_model.py           # Trains K-Means and saves results
├── models/
│   ├── kmeans_model.pkl           # Saved model
│   └── scaler.pkl                 # Saved scaler
├── app.py                         # Streamlit interface
├── results/
│   ├── segments_summary.md        # Cluster profiles and business insights
│   └── charts/                    # Elbow, silhouette, cluster charts
├── docs/index.html                # Live results page (GitHub Pages)
├── requirements.txt
└── README.md
```

## How to run
```bash
pip install -r requirements.txt
python src/make_data.py        # optional: recreate the dataset
python src/cluster_model.py    # train, save model, charts and results
streamlit run app.py           # optional interface
```
Run all commands from the project root folder.

## Results
- Best k = **5** (silhouette score **0.657**)
- Segments: Premium Spenders, Careful Wealthy, Enthusiastic Young Shoppers, Mainstream Shoppers, Budget Savers
- Details: `results/segments_summary.md`

## Limitations
The dataset is synthetic, only two features are used, and K-Means assumes round, similar-sized clusters. Real customer data would be noisier. See `results/segments_summary.md`.

## Tools
Python 3, pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, Streamlit, Git and GitHub.
