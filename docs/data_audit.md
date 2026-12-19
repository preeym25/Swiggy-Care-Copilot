# Data Audit Report

- **Shape:** 4080 x 21
- **Exact Duplicate Rows:** 80

## Column Data Types & Missing Values

| Column               | Data Type   |   Missing Values |
|:---------------------|:------------|-----------------:|
| order_id             | str         |                0 |
| customer_id          | str         |                0 |
| order_date           | str         |                0 |
| order_hour           | int64       |                0 |
| city                 | str         |                0 |
| city_tier            | str         |                0 |
| cuisine_category     | str         |                0 |
| membership_level     | str         |                0 |
| payment_mode         | str         |                0 |
| weather              | str         |                0 |
| items_count          | int64       |                0 |
| order_value_inr      | int64       |                0 |
| delivery_distance_km | float64     |                0 |
| promised_eta_min     | int64       |                0 |
| actual_delivery_min  | int64       |                0 |
| restaurant_rating    | float64     |              169 |
| customer_age         | float64     |              195 |
| customer_tenure_days | int64       |                0 |
| orders_last_90d      | int64       |                0 |
| avg_order_value_inr  | int64       |                0 |
| refund_requested     | int64       |                0 |

## Numeric Summary Statistics

|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |      4080    |       4080    |           4080    |                4080    |            4080    |               4080    |             3911    |        3885    |                4080    |           4080    |               4080    |            4080    |
| mean  |        17.28 |          3.59 |            397.34 |                   4.13 |              36.51 |                 50.96 |                4.08 |          40.8  |                 557.57 |             10.91 |                370.72 |               0.11 |
| std   |         3.78 |          1.58 |            370.4  |                   2.37 |               9.92 |                 18.84 |                0.49 |          13.89 |                 293.42 |              5.78 |                184.17 |               0.31 |
| min   |        10    |          1    |             95    |                   0.4  |              15    |                 13    |                2.5  |          18    |                   3    |              1    |                156    |               0    |
| 25%   |        14    |          2    |            244.75 |                   2.4  |              29    |                 39    |                3.7  |          28    |                 417.75 |              5    |                262    |               0    |
| 50%   |        18    |          3    |            312    |                   3.7  |              35    |                 49    |                4.1  |          41    |                 588    |             13    |                298.5  |               0    |
| 75%   |        20    |          5    |            430    |                   5.4  |              42    |                 59    |                4.4  |          53    |                 755    |             15    |                355    |               0    |
| max   |        23    |          9    |           8874    |                  14    |              80    |                290    |                5    |          65    |                1309    |             22    |                963    |               1    |

## Cleaning Decisions & Justifications (Task 5)

1. **Exact Duplicate Removal (`drop_duplicates(keep='first')`):** Removed 80 exact duplicate rows (`4080 -> 4000` orders) while keeping the first occurrence so repeated ingestion records do not bias EDA summaries or model training.
2. **Date Parsing (`pd.to_datetime(..., format='%d-%m-%Y')`):** Explicitly parsed `order_date` using the Indian `DD-MM-YYYY` format to avoid month/day inversion on ambiguous dates (e.g., `04-05-2026`).
3. **Median Imputation (`restaurant_rating` & `customer_age`):** Computed medians on the deduplicated DataFrame (`restaurant_rating = 4.1` for 165 missing rows; `customer_age = 41.0` for 189 missing rows) instead of dropping rows, preserving sample size and resisting skew.
4. **IQR Outlier Flagging (`is_high_value_order`):** Flagged `order_value_inr` outside `[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]` (`[-31.0, 705.0]`, 410 orders including the 8 extreme orders up to `8874` INR) rather than deleting rows, because legitimate high-value orders carry real refund-risk signal.
5. **Index Reset (`reset_index(drop=True)`):** Normalized row indices from `0` to `3999` after deduplication before saving `data/processed/orders_clean.csv`.

## Feature Engineering Audit Notes (Task 6)

- **Distance Bin Edges (`distance_band`):** `delivery_distance_km` (observed range `0.4`–`14.0` km) is binned with edges `[0.0, 2.0, 5.0, 8.0, inf]` into `0-2km` (hyperlocal), `2-5km` (standard), `5-8km` (extended), and `8km+` (long-haul), retained as the `distance_band` column in `orders_features.csv` and one-hot encoded during Part B modelling.
- **Why Alphabetical Encoding Fails (`membership_level_code`):** Alphabetical encoding (such as default `LabelEncoder`) maps `Basic -> 0`, `Gold -> 1`, `Silver -> 2`, which places `Gold` between `Basic` and `Silver` and breaks true tier order (`Basic < Silver < Gold`). Explicit ordinal mapping (`Basic: 0, Silver: 1, Gold: 2`) preserves tier ordering.
- **Why Scaling Waits Until Part B:** Fitting scalers (e.g., `StandardScaler`) before the train/test split leaks test-set mean and variance into training features. Unscaled numeric features and retained IDs (`order_id`, `customer_id`) plus target (`refund_requested`) are saved so Part B fits scaling inside the training pipeline only.
- **Known Simplification:** Part A median imputation (`restaurant_rating`, `customer_age`) and IQR outlier fences (`is_high_value_order`) are computed across the full deduplicated dataset rather than per-fold, `membership_level_code` treats tier gaps (`0, 1, 2`) as equidistant, and `customer_id` is retained without customer-level temporal aggregates (requiring group/time-aware splitting in Part B).
