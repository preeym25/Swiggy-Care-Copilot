# Policy Retrieval & Grounded Answers Report (Part D)

## 1. Chunking Comparison (`src/rag.py`)

- **Section chunker (`P01`–`P12`):** `12` chunks (one complete policy rule per chunk).
- **Fixed-size chunker (`200` characters):** `15` chunks.

### Three Fixed-Size Mid-Word / Mid-Sentence Examples

| Chunk ID   | Start / End Snippet                                                                                    | Boundary Issue                                                                                    |
|:-----------|:-------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------|
| F02        | ' more after the promised ETA, the credit is 1' ... 'Approved refunds go back to the original paym'    | Begins mid-sentence (' more after...') and ends mid-word ('...original paym').                    |
| F03        | 'ent method. Wallet refunds are instant, UPI r' ... 'refund is approved, not when the order was pl'    | Begins mid-word ('ent method...') and ends mid-word ('...was pl').                                |
| F04        | 'aced.\n\n## P03 - Missing or Wrong Items\nA miss' ... 'fected item or arrange a replacement delivery' | Begins mid-word ('aced....') and splits P03 mid-sentence before 'whichever the customer prefers'. |

**Impact on meaning:** Cutting across word boundaries turns `payment` into `paym` + `ent` and `placed` into `pl` + `aced`, producing out-of-vocabulary subword noise for embeddings, while mid-sentence cuts separate eligibility conditions (e.g. reporting deadlines) from the remedies that belong to them.

## 2. Embeddings & Cosine Similarity Verification

- Both section (`12 x 384`) and fixed-size (`15 x 384`) embedding matrices were generated with `all-MiniLM-L6-v2` and asserted to have `384` columns.
- Section store persisted to `data/processed/policy_store.json` (plain JSON with `chunk_id`, `text`, `vector`).
- **Verification against `sklearn.metrics.pairwise.cosine_similarity` (25 pairs):** Largest absolute difference = **`1.68e-07`** (`< 1e-6`).

## 3. Retrieval Evaluation (12 Labelled Questions)

| Method                            |   Chunks | Hit@1         | Hit@3         |
|:----------------------------------|---------:|:--------------|:--------------|
| Section Chunker + MiniLM          |       12 | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed 200-char Chunker + MiniLM   |       15 | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword Baseline (Section Chunks) |       12 | 5/12 (41.7%)  | 6/12 (50.0%)  |

### Per-Question Top-1 Results & Gap Analysis

|   # | Question                                                              | True   | Section Top-1   | Fixed Top-1   | Keyword Top-1   | Gap / Failure Note                                                                                                                           |
|----:|:----------------------------------------------------------------------|:-------|:----------------|:--------------|:----------------|:---------------------------------------------------------------------------------------------------------------------------------------------|
|   1 | My food reached after an hour, do I get anything for the wait?        | P01    | P04 (0.446)     | F05 (P03/P04) | P04 (hits=2)    | Semantic miss (P04 ranked #1): Vocabulary gap: 'reached after an hour / wait' vs 'arrives ... after promised ETA'; P04 overlapped on 'food'. |
|   2 | How long until the money is back in my bank account after cancelling? | P02    | P02 (0.534)     | F03 (P02)     | P05 (hits=1)    | Vocabulary gap: 'money back / bank account / cancelling' vs 'original payment method / approved'.                                            |
|   3 | They forgot to include my raita                                       | P03    | P03 (0.308)     | F04 (P02/P03) | P01 (hits=0)    | Vocabulary gap: 'forgot / raita' vs 'missing or incorrect item'.                                                                             |
|   4 | The biryani was stone cold and soggy when it arrived                  | P04    | P04 (0.2763)    | F05 (P03/P04) | P04 (hits=1)    | All methods matched.                                                                                                                         |
|   5 | Amount debited from my UPI but the order did not go through           | P05    | P05 (0.519)     | F06 (P04/P05) | P02 (hits=2)    | Vocabulary gap: 'debited / did not go through' vs 'deducted / not confirmed'.                                                                |
|   6 | Can I pay by cash for a 3000 rupee order?                             | P06    | P06 (0.5507)    | F08 (P06/P07) | P01 (hits=1)    | Vocabulary gap: 'pay by cash / 3000 rupee' vs 'Cash on Delivery / 2000 INR'.                                                                 |
|   7 | I changed my mind right after placing the order, any charge?          | P07    | P07 (0.4088)    | F09 (P07)     | P07 (hits=3)    | All methods matched.                                                                                                                         |
|   8 | Can I use two coupons together?                                       | P08    | P08 (0.4246)    | F10 (P07/P08) | P01 (hits=0)    | Vocabulary gap: 'two coupons together' vs 'one promo code'.                                                                                  |
|   9 | I got a new SIM and need to update my registered number               | P09    | P09 (0.4905)    | F11 (P08/P09) | P09 (hits=2)    | All methods matched.                                                                                                                         |
|  10 | The app freezes whenever I open the cart                              | P10    | P10 (0.5306)    | F13 (P10/P11) | P10 (hits=1)    | All methods matched.                                                                                                                         |
|  11 | Do Gold members pay delivery fee on small orders?                     | P11    | P11 (0.6623)    | F08 (P06/P07) | P11 (hits=4)    | All methods matched.                                                                                                                         |
|  12 | Nobody solved my issue for three days, who do I talk to?              | P12    | P03 (0.3322)    | F15 (P12)     | P02 (hits=1)    | Semantic miss (P03 ranked #1): Vocabulary gap: 'solved / three days / talk to' vs 'unresolved 48 hours / senior care executive'.             |

## 4. Hallucination Check (`MIN_SCORE = 0.20`)

- **Chosen `MIN_SCORE`:** **`0.2`**
- **Evidence:** Across the 3 out-of-scope queries, the highest top-1 cosine similarity is `0.1381` (`Recommend a good laptop under 60000 rupees`), whereas the lowest top-1 cosine similarity among all 12 in-scope policy questions is `0.2763` (`Q04`). Setting `MIN_SCORE = 0.20` sits cleanly in the `[0.1381, 0.2763]` margin.
- **In-scope accuracy under `MIN_SCORE = 0.20`:** **10/12** return the exact expected policy ID (`Q01` returns `[P04]` and `Q12` returns `[P03]` due to top-1 semantic ranking), and **0/12** are wrongly refused.
- **Out-of-scope refusal accuracy:** **3/3** return exact `No policy found for this question.`

| Type         | Query                                                                 | Expected   |   Top-1 Score | Cited / Status   | Answer Preview                                                                                                                                                                                                                                                   |
|:-------------|:----------------------------------------------------------------------|:-----------|--------------:|:-----------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| In-Scope     | My food reached after an hour, do I get anything for the wait?        | P01        |        0.446  | P04              | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          |
| In-Scope     | How long until the money is back in my bank account after cancelling? | P02        |        0.534  | P02              | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| In-Scope     | They forgot to include my raita                                       | P03        |        0.308  | P03              | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         |
| In-Scope     | The biryani was stone cold and soggy when it arrived                  | P04        |        0.2763 | P04              | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          |
| In-Scope     | Amount debited from my UPI but the order did not go through           | P05        |        0.519  | P05              | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]                               |
| In-Scope     | Can I pay by cash for a 3000 rupee order?                             | P06        |        0.5507 | P06              | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                              |
| In-Scope     | I changed my mind right after placing the order, any charge?          | P07        |        0.4088 | P07              | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                   |
| In-Scope     | Can I use two coupons together?                                       | P08        |        0.4246 | P08              | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                                 |
| In-Scope     | I got a new SIM and need to update my registered number               | P09        |        0.4905 | P09              | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]                    |
| In-Scope     | The app freezes whenever I open the cart                              | P10        |        0.5306 | P10              | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                    |
| In-Scope     | Do Gold members pay delivery fee on small orders?                     | P11        |        0.6623 | P11              | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                               |
| In-Scope     | Nobody solved my issue for three days, who do I talk to?              | P12        |        0.3322 | P03              | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         |
| Out-of-Scope | What is the capital of Australia?                                     | Refusal    |        0.0207 | REFUSED          | No policy found for this question.                                                                                                                                                                                                                               |
| Out-of-Scope | Recommend a good laptop under 60000 rupees                            | Refusal    |        0.1381 | REFUSED          | No policy found for this question.                                                                                                                                                                                                                               |
| Out-of-Scope | How do I invest in mutual funds?                                      | Refusal    |        0.0462 | REFUSED          | No policy found for this question.                                                                                                                                                                                                                               |

## 5. RAG vs Fine-Tuning

Retrieval-augmented generation suits a care policy handbook far better than fine-tuning because operational rules—such as the 30-minute (50 INR) and 60-minute (100 INR) delay compensation thresholds, COD caps, or refund day SLAs—change frequently and can be updated immediately by editing `data/raw/policies.md` and re-embedding 12 chunks without retraining model weights. Retrieval also forces answers to quote an explicit policy section (`[P01]`–`[P12]`), preventing outdated rules from remaining memorized inside neural weights. By contrast, **refund-risk prediction (Part B)**—or **ticket text classification (Part C)**—is far better served by a trained supervised model (XGBoost / PyTorch MLP) because predicting refund probability or routing noisy complaints requires learning statistical patterns across thousands of historical examples rather than looking up one reference paragraph.
