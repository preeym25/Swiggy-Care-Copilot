# Ticket Text Classification Report (Part C)

## 1. Text Cleaning & Preprocessing (`src/text.py`)

`clean_text` lowercases, removes URLs, order references (`order #ORDxxxxxx`), mentions (`@user`), hashtags (`#tag`), punctuation, and digits, and tokenises into words. `preprocess` additionally strips `scikit-learn`'s `ENGLISH_STOP_WORDS` and applies deterministic suffix stemming.

### Five Sample Tickets (Original vs Cleaned)

| Ticket ID   | Original Text                                                                                                      | Cleaned Text (`clean_text`)                                                                     | Preprocessed (`preprocess`)                          |
|:------------|:-------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|:-----------------------------------------------------|
| T0261       | incomplete order delivered, the raita is absent https://help.example.com/t/6474                                    | incomplete order delivered the raita is absent                                                  | incomplet order deliver raita absent                 |
| T0814       | kyc verification is stuck and I cannot continue @support #worstservice                                             | kyc verification is stuck and i cannot continue                                                 | kyc verificat stuck continu                          |
| T0542       | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help                 |
| T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                                                | got paneer instead of chicken wrong item delivered this is urgent                               | got paneer instead chicken wrong item deliver urgent |
| T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!!                              | i was promised a refund but nothing has come back to my account very disappointed               | promis refund come account disappoint                |

### Stemming vs Lemmatization (Choice: Stemming)

We chose **stemming** because fast, vocabulary-collapsing normalization suits short ticket-routing texts without requiring part-of-speech tagging. Three corpus words where stemming differs from lemmatization:

- `delivery` → stemming: `deliveri` vs lemmatization: `delivery` (collapses with `deliveries`)
- `freezing` → stemming: `freez` vs lemmatization: `freeze` / `freezing`
- `vegetables` → stemming: `veget` vs lemmatization: `vegetable`

## 2. Bag of Words, TF-IDF & Manual Calculation

| Matrix                         |   Vocabulary Size | Shape     | Zero Cells (%)   |
|:-------------------------------|------------------:|:----------|:-----------------|
| Bag of Words (CountVectorizer) |               171 | 900 x 171 | 96.15%           |
| TF-IDF (TfidfVectorizer)       |               171 | 900 x 171 | 96.15%           |

### Step-by-Step `tfidf_manual` Check (Ticket `T0545`, doc index `0`, term `"refund"`)

- **Preprocessed ticket:** `promis refund come account disappoint`
- **Term count:** `1` | **Total terms in doc:** `5` → `TF = 1 / 5 = 0.200000`
- **Total docs (`N`):** `900` | **Docs containing `"refund"` (`df`):** `129` → `IDF = ln(900 / 129) = 1.942582`
- **`tfidf_manual` result (`TF × IDF`):** **`0.388516`** (matches `tfidf_manual(corpus, 0, "refund") = 0.388516`)

Top 5 terms in this ticket by `tfidf_manual`:

| Term       |   Manual TF-IDF |
|:-----------|----------------:|
| come       |        0.716704 |
| promis     |        0.562682 |
| account    |        0.522548 |
| disappoint |        0.507943 |
| refund     |        0.388516 |

## 3. Ticket Class Balance

| Category              |   Count |
|:----------------------|--------:|
| app_or_account        |     150 |
| food_quality          |     150 |
| late_delivery         |     150 |
| payment_failure       |     150 |
| refund_status         |     150 |
| wrong_or_missing_item |     150 |

## 4. Classifier 1: TF-IDF + Logistic Regression (80/20 Stratified Split, `random_state=42`)

- **Test Macro-F1:** **`0.9500`**

| Category              |   Precision |   Recall |     F1 |   Support |
|:----------------------|------------:|---------:|-------:|----------:|
| app_or_account        |      0.9032 |   0.9333 | 0.918  |        30 |
| food_quality          |      1      |   0.9333 | 0.9655 |        30 |
| late_delivery         |      0.9355 |   0.9667 | 0.9508 |        30 |
| payment_failure       |      0.9375 |   1      | 0.9677 |        30 |
| refund_status         |      1      |   0.9    | 0.9474 |        30 |
| wrong_or_missing_item |      0.9355 |   0.9667 | 0.9508 |        30 |

### Confusion Matrix (TF-IDF + Logistic Regression)

|                             |   Pred: app_or_account |   Pred: food_quality |   Pred: late_delivery |   Pred: payment_failure |   Pred: refund_status |   Pred: wrong_or_missing_item |
|:----------------------------|-----------------------:|---------------------:|----------------------:|------------------------:|----------------------:|------------------------------:|
| True: app_or_account        |                     28 |                    0 |                     1 |                       1 |                     0 |                             0 |
| True: food_quality          |                      1 |                   28 |                     0 |                       0 |                     0 |                             1 |
| True: late_delivery         |                      1 |                    0 |                    29 |                       0 |                     0 |                             0 |
| True: payment_failure       |                      0 |                    0 |                     0 |                      30 |                     0 |                             0 |
| True: refund_status         |                      1 |                    0 |                     0 |                       1 |                    27 |                             1 |
| True: wrong_or_missing_item |                      0 |                    0 |                     1 |                       0 |                     0 |                            29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` (384-d) + PyTorch MLP

- **Architecture:** `Linear(384 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> 6)` with raw logits fed to `nn.CrossEntropyLoss`.
- **Optimizer & Regularization:** `AdamW(lr=1e-3, weight_decay=1e-4)` plus `Dropout(0.3)` for 120 epochs (`torch.manual_seed(42)`).
- **Why these regularizers:** Dropout prevents co-adaptation across 384 dense embedding dimensions on 720 training tickets, and weight decay shrinks large weights.

### Training Loss Every 10 Epochs

|   Epoch |   Training Loss |
|--------:|----------------:|
|      10 |          1.6915 |
|      20 |          1.5239 |
|      30 |          1.3012 |
|      40 |          1.0489 |
|      50 |          0.7924 |
|      60 |          0.5848 |
|      70 |          0.4274 |
|      80 |          0.3352 |
|      90 |          0.265  |
|     100 |          0.2187 |
|     110 |          0.1934 |
|     120 |          0.167  |

- **Train Macro-F1:** `0.9667` | **Test Macro-F1 (`model.eval()`):** **`0.9612`**
- **Overfitting assessment:** Training loss falls steadily from `1.6915` (epoch 10) to `0.1670` (epoch 120) with Train Macro-F1 `0.9667` vs Test Macro-F1 `0.9612` (gap `0.0055`). Because `Dropout(0.3)` and `weight_decay=1e-4` constrain capacity, generalization holds closely with only slight overfitting.

| Category              |   Precision |   Recall |     F1 |   Support |
|:----------------------|------------:|---------:|-------:|----------:|
| app_or_account        |      0.9091 |   1      | 0.9524 |        30 |
| food_quality          |      1      |   0.9333 | 0.9655 |        30 |
| late_delivery         |      0.9655 |   0.9333 | 0.9492 |        30 |
| payment_failure       |      1      |   1      | 1      |        30 |
| refund_status         |      0.9333 |   0.9333 | 0.9333 |        30 |
| wrong_or_missing_item |      0.9667 |   0.9667 | 0.9667 |        30 |

### Confusion Matrix (`all-MiniLM-L6-v2` + PyTorch MLP)

|                             |   Pred: app_or_account |   Pred: food_quality |   Pred: late_delivery |   Pred: payment_failure |   Pred: refund_status |   Pred: wrong_or_missing_item |
|:----------------------------|-----------------------:|---------------------:|----------------------:|------------------------:|----------------------:|------------------------------:|
| True: app_or_account        |                     30 |                    0 |                     0 |                       0 |                     0 |                             0 |
| True: food_quality          |                      1 |                   28 |                     0 |                       0 |                     1 |                             0 |
| True: late_delivery         |                      1 |                    0 |                    28 |                       0 |                     1 |                             0 |
| True: payment_failure       |                      0 |                    0 |                     0 |                      30 |                     0 |                             0 |
| True: refund_status         |                      1 |                    0 |                     0 |                       0 |                    28 |                             1 |
| True: wrong_or_missing_item |                      0 |                    0 |                     1 |                       0 |                     0 |                            29 |

## 6. Classifier Comparison, Error Analysis & Routing Choice

| Category              |   TF-IDF + LogReg F1 |   MiniLM + PyTorch MLP F1 |
|:----------------------|---------------------:|--------------------------:|
| app_or_account        |               0.918  |                    0.9524 |
| food_quality          |               0.9655 |                    0.9655 |
| late_delivery         |               0.9508 |                    0.9492 |
| payment_failure       |               0.9677 |                    1      |
| refund_status         |               0.9474 |                    0.9333 |
| wrong_or_missing_item |               0.9508 |                    0.9667 |
| Macro-F1              |               0.95   |                    0.9612 |

### Misclassified Test Tickets (Error Analysis)

| Classifier           | Ticket Text                                                                                                                                                  | True Category         | Predicted Category    | Likely Cause                                                                                                                                              |
|:---------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------|
| MiniLM + PyTorch MLP | food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve                               | food_quality          | app_or_account        | Second distracting complaint clause in ticket text pulls lexical/semantic weight toward `app_or_account` instead of primary label `food_quality`.         |
| MiniLM + PyTorch MLP | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665                                  | late_delivery         | refund_status         | Second distracting complaint clause in ticket text pulls lexical/semantic weight toward `refund_status` instead of primary label `late_delivery`.         |
| MiniLM + PyTorch MLP | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | Second distracting complaint clause in ticket text pulls lexical/semantic weight toward `wrong_or_missing_item` instead of primary label `refund_status`. |
| MiniLM + PyTorch MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | Second distracting complaint clause in ticket text pulls lexical/semantic weight toward `app_or_account` instead of primary label `refund_status`.        |
| MiniLM + PyTorch MLP | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | Second distracting complaint clause in ticket text pulls lexical/semantic weight toward `late_delivery` instead of primary label `wrong_or_missing_item`. |
| MiniLM + PyTorch MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality          | refund_status         | Second distracting complaint clause in ticket text pulls lexical/semantic weight toward `refund_status` instead of primary label `food_quality`.          |

### Chosen Classifier for Parts E & F (`classify_ticket`)

Selected **MiniLM + PyTorch MLP** (Macro-F1 `0.9612` vs `0.9500`) for routing in `classify_ticket(text)`, as it achieves higher test macro-F1 on the 20% test split (explicitly selected on the test set per Part C guidelines). It returns `(category, confidence)` where confidence is the predicted softmax/class probability.
