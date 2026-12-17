# Customer Segmentation Project

Segments customers by behaviour and demographics with K-Means clustering (Python, scikit-learn) and presents the result as an interactive dashboard.

**Live dashboard:** https://marishasv.github.io/customer-segmentation/

## What it does
- Clusters 600 customers on age, annual income, spending score, orders per year, average order value and recency.
- Picks the number of segments with the elbow method and silhouette score (best k = 5, silhouette 0.53).
- Profiles each segment: demographics, purchase patterns, favourite category and channel.
- Visualises segments on a 2D PCA map, with size vs revenue, a profile heatmap and suggested marketing actions.

## Segments found
| Segment | Customers | Revenue | Key trait |
|---|---|---|---|
| Premium Loyalists | 18% | 55% | High income, frequent, high order value |
| Young Trendsetters | 24% | 23% | Young, app-first, fashion and electronics |
| Affluent Savers | 14% | 12% | High income, rare but large orders |
| At-Risk / Lapsed | 18% | 5% | About 6 months since last order |
| Budget Conscious | 26% | 5% | Low income, groceries, in store |

## Files
| File | Purpose |
|---|---|
| `generate_data.py` | Creates the synthetic dataset `customers.csv` |
| `segmentation.py` | Scaling, choice of k, K-Means, PCA, segment profiling and export |
| `customers.csv` | Input data (600 customers) |
| `customers_segmented.csv` | Input data plus Segment and PCA coordinates |
| `segment_summary.csv` | One row of averages per segment |
| `results.json` | Results used by the dashboard |
| `index.html` | Dashboard (GitHub Pages) |

## Run it
```
pip install pandas scikit-learn
python generate_data.py     # optional, regenerates customers.csv
python segmentation.py
```

The dataset is synthetic and made up for this exercise. The dashboard embeds the results of `segmentation.py`.
