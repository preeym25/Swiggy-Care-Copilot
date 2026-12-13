# Exploratory Data Analysis (EDA) Findings

Computed on the deduplicated, cleaned order dataset (`data/processed/orders_clean.csv`, 4,000 orders across 21 original columns + `is_high_value_order`).

## (a) 5-Number Summaries & Most Skewed Feature

| Feature              |   min |    25% |   50% |    75% |    max |
|:---------------------|------:|-------:|------:|-------:|-------:|
| order_hour           | 10.00 |  14.00 | 18.00 |  20.00 |  23.00 |
| items_count          |  1.00 |   2.00 |  3.00 |   5.00 |   9.00 |
| order_value_inr      | 95.00 | 245.00 | 311.00| 429.00 |8874.00 |
| delivery_distance_km |  0.40 |   2.40 |  3.70 |   5.40 |  14.00 |
| promised_eta_min     | 15.00 |  29.00 | 35.00 |  42.00 |  80.00 |
| actual_delivery_min  | 13.00 |  39.00 | 49.00 |  59.00 | 290.00 |
| restaurant_rating    |  2.50 |   3.80 |  4.10 |   4.40 |   5.00 |
| customer_age         | 18.00 |  29.00 | 41.00 |  52.00 |  65.00 |
| customer_tenure_days |  3.00 | 416.00 |588.00 | 755.00 |1309.00 |
| orders_last_90d      |  1.00 |   5.00 | 13.00 |  15.00 |  22.00 |
| avg_order_value_inr  |156.00 | 262.00 |299.00 | 355.00 | 963.00 |
| refund_requested     |  0.00 |   0.00 |  0.00 |   0.00 |   1.00 |

- **Most skewed feature:** `order_value_inr` with sample skewness **`12.5939`** (strongly right-skewed due to the high-AOV customer segment and 8 injected high-value orders between 4,500 and 8,874 INR).
- **Next most skewed features:** `actual_delivery_min` (`2.5992`), binary target `refund_requested` (`2.5480`), `avg_order_value_inr` (`1.6085`), and `delivery_distance_km` (`1.0649`).

## (b) 1.5 × IQR Outlier Counts

Using fences $[\text{Q1} - 1.5 \times \text{IQR},\ \text{Q3} + 1.5 \times \text{IQR}]$ across all 4,000 cleaned rows:

| Feature              |     Q1 |     Q3 |    IQR | Lower Fence | Upper Fence | Outlier Count |
|:---------------------|-------:|-------:|-------:|------------:|------------:|--------------:|
| avg_order_value_inr  | 262.00 | 355.00 |  93.00 |      122.50 |      494.50 |           720 |
| order_value_inr      | 245.00 | 429.00 | 184.00 |      -31.00 |      705.00 |           410 |
| delivery_distance_km |   2.40 |   5.40 |   3.00 |       -2.10 |        9.90 |           105 |
| actual_delivery_min  |  39.00 |  59.00 |  20.00 |        9.00 |       89.00 |           105 |
| promised_eta_min     |  29.00 |  42.00 |  13.00 |        9.50 |       61.50 |            81 |
| restaurant_rating    |   3.80 |   4.40 |   0.60 |        2.90 |        5.30 |            23 |
| customer_tenure_days | 416.00 | 755.00 | 339.00 |      -92.50 |     1263.50 |            12 |
| order_hour           |  14.00 |  20.00 |   6.00 |        5.00 |       29.00 |             0 |
| items_count          |   2.00 |   5.00 |   3.00 |       -2.50 |        9.50 |             0 |
| customer_age         |  29.00 |  52.00 |  23.00 |       -5.50 |       86.50 |             0 |
| orders_last_90d      |   5.00 |  15.00 |  10.00 |      -10.00 |       30.00 |             0 |

*(Note: Binary target `refund_requested` has `Q1 = 0, Q3 = 0, IQR = 0`, so all 427 positive rows fall above the upper fence `0.00`.)*

## (c) Correlations with `refund_requested` Sorted by $|r|$

| Feature              |   Pearson $r$ |      $|r|$ |
|:---------------------|--------------:|-----------:|
| actual_delivery_min  |       +0.3323 |     0.3323 |
| restaurant_rating    |       -0.1200 |     0.1200 |
| order_hour           |       +0.0784 |     0.0784 |
| items_count          |       +0.0503 |     0.0503 |
| avg_order_value_inr  |       +0.0366 |     0.0366 |
| orders_last_90d      |       -0.0364 |     0.0364 |
| customer_tenure_days |       -0.0175 |     0.0175 |
| delivery_distance_km |       +0.0161 |     0.0161 |
| promised_eta_min     |       +0.0143 |     0.0143 |
| customer_age         |       -0.0072 |     0.0072 |
| order_value_inr      |       +0.0032 |     0.0032 |

- **Key takeaway:** Longer `actual_delivery_min` (`+0.3323`) and lower `restaurant_rating` (`-0.1200`) have the strongest linear associations with refund requests, while raw `order_value_inr` (`+0.0032`) and `customer_age` (`-0.0072`) show near-zero linear correlation.

## (d) Group-By Refund Rates

### By `city_tier`

| city_tier | Orders | Refunds | Refund Rate |
|:----------|-------:|--------:|------------:|
| Tier-2    |    817 |     107 |      13.10% |
| Metro     |  3,183 |     320 |      10.05% |

### By `payment_mode`

| payment_mode     | Orders | Refunds | Refund Rate |
|:-----------------|-------:|--------:|------------:|
| Cash on Delivery |    694 |      84 |      12.10% |
| Wallet           |    406 |      46 |      11.33% |
| Card             |    743 |      80 |      10.77% |
| UPI              |  2,157 |     217 |      10.06% |

### By `weather`

| weather | Orders | Refunds | Refund Rate |
|:--------|-------:|--------:|------------:|
| Rain    |    770 |     113 |      14.68% |
| Clear   |  3,230 |     314 |       9.72% |

- **Key takeaway:** Refund rates are noticeably higher during **Rain** (`14.68%` vs `9.72%` in Clear weather) and in **Tier-2** cities (`13.10%` vs `10.05%` in Metro cities), consistent with delivery delay drivers.
