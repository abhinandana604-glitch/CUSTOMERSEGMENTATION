# Segment Summary

K-Means with k = 5 (chosen by silhouette score 0.657 and the elbow plot) on scaled Annual Income and Spending Score for 200 customers.

| Segment | Customers | Avg age | Avg income (k$) | Avg spending score | What it means | Suggested action |
|---|---|---|---|---|---|---|
| Premium Spenders | 38 | 30.4 | 88.0 | 82.9 | High income and high spending | Loyalty tiers, early access to new products |
| Careful Wealthy | 37 | 40.7 | 86.9 | 15.9 | High income but spend little | Quality and value messaging, personalised offers to raise interest |
| Enthusiastic Young Shoppers | 42 | 27.2 | 28.6 | 72.3 | Low income but spend a lot | Discounts, student/youth offers, trend items |
| Mainstream Shoppers | 43 | 42.2 | 56.7 | 50.6 | Average on both | Regular promotions, bundles |
| Budget Savers | 40 | 42.6 | 28.6 | 19.0 | Low income, low spending | Low-cost essentials, clearance sales |

## Limitations
- The dataset is self-created (synthetic), so the clear separation is partly by design; real data is usually messier and gives lower silhouette scores.
- Only two features were used. Age, gender and purchase history could change the segments.
- K-Means assumes round, similar-sized clusters and is sensitive to outliers and the random start.
- Segment names are human interpretations; clusters show similarity, not cause.
