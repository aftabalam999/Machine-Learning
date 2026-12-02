# Retail Customer Segmentation (K-Means Clustering)

A beginner-friendly, end-to-end Machine Learning project that groups wholesale customers into distinct segments based on their annual spending habits, and serves those predictions through an interactive **Flask web application**.

---

## 1. What Is This Project & What Does It Do?

Imagine you run a wholesale distribution company selling six categories of products (`Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, and `Delicassen`). You have **440 customers**, but no predefined labels telling you which "type" of buyer each customer is.

**Customer Segmentation** solves this by automatically discovering natural groups of customers with similar purchasing behavior.

### What this project does:
1. **Trains an Unsupervised ML Model** in [Retail_Customer_Segmentation_KMeans.ipynb](Retail_Customer_Segmentation_KMeans.ipynb) using **K-Means Clustering** on [Wholesale_customers_data.csv](Wholesale_customers_data.csv).
2. **Discovers 3 Customer Segments** (`K = 3`) from the data without ever seeing customer labels.
3. **Saves the Trained Pipeline** (the K-Means model, feature scaler, feature names, and segment descriptions) to [model/retail_customer_segmentation.joblib](model/retail_customer_segmentation.joblib).
4. **Serves a Web App & JSON API** via [app.py](app.py) where you can enter any customer's annual spending and immediately see:
   - Which cluster/segment they belong to.
   - How their spending compares against that cluster's typical (centroid) spending.

---

## 2. Project Structure

```text
Retail_Customer_Segmentation/
├── Retail_Customer_Segmentation_KMeans.ipynb  # Data exploration, training, evaluation & model export
├── Wholesale_customers_data.csv               # UCI Wholesale Customers dataset (440 rows, 8 columns)
├── app.py                                     # Flask web server & /api/predict JSON endpoint
├── model/
│   └── retail_customer_segmentation.joblib    # Saved KMeans model + StandardScaler + metadata
├── templates/
│   └── index.html                             # Web UI (form, presets, comparison bars, segment cards)
└── static/
    └── style.css                              # Styling for the web UI
```

---

## 3. Understanding the Concepts From Scratch

If you are new to Machine Learning, here is every concept used in this project explained from the ground up.

### A. Unsupervised Learning & K-Means Clustering
- **Supervised Learning** learns from labeled examples (e.g., emails already marked as *spam* or *not spam*).
- **Unsupervised Learning** has **no labels**. The algorithm looks at raw features and finds structure on its own.
- **K-Means** is a clustering algorithm that groups data into `K` clusters:
  1. It places `K` center points (**centroids**) in the feature space (`init="k-means++"` picks smart starting positions).
  2. Each customer is assigned to the **nearest centroid** using Euclidean distance.
  3. Each centroid moves to the average position of all customers assigned to it.
  4. Steps 2–3 repeat until the assignments stop changing.

### B. Why `Channel` and `Region` Are Excluded
The dataset has 8 columns: `Channel`, `Region`, and the 6 spending columns.
- `Channel` (`1` = Horeca [Hotel/Restaurant/Café], `2` = Retail) and `Region` are categorical metadata, **not spending behavior**.
- We exclude them during training so the model groups customers purely by *what they buy*.
- Afterward, we cross-check our clusters against `Channel` as a **sanity check** to see if the discovered clusters align with real-world business types.

### C. Why We Apply `log1p` Before Scaling
Spending data is heavily **right-skewed**: most customers spend moderate amounts, while a few spend massive amounts (for example, `Fresh` ranges from `3` to `112,151`).
- Skewed data pulls K-Means centroids toward extreme outliers.
- `np.log1p(x)` computes $\ln(1 + x)$. It compresses large values so outliers don't dominate, while safely handling `0` (since $\ln(1 + 0) = 0$).

### D. Why We Use `StandardScaler`
K-Means measures **distance** between points. If `Fresh` ranges up to `112,151` and `Delicassen` has a median of `965.5`, differences in `Fresh` would completely drown out `Delicassen`.
- `StandardScaler` transforms every feature so it has **mean = 0** and **standard deviation = 1** ($z = \frac{x - \mu}{\sigma}$).
- Every product category now contributes fairly to distance calculations.

### E. Choosing the Number of Clusters (`K = 3`)
K-Means requires us to pick `K` ahead of time. The notebook tests `K = 2` through `10` using two metrics:
- **Inertia (Elbow Method):** Total squared distance of every point to its cluster center. Lower is tighter, but inertia *always* drops as `K` increases, so we look for an "elbow" where improvement slows down.
- **Silhouette Score:** Ranges from `-1` to `+1` and measures how well-separated clusters are.
- **Why `K = 3`?** `K = 2` has a slightly higher silhouette score (`0.29`), but only splits customers into two coarse groups. `K = 3` keeps a comparable silhouette score (`0.2594`, inertia `1553.42`) while giving **three actionable business segments**. Beyond `K = 3`, the silhouette score does not improve.

### F. What PCA Does in This Project
Humans can't easily visualize 6-dimensional data (6 spending categories). **PCA (Principal Component Analysis)** compresses the 6 scaled features into 2 axes (`PCA 1` and `PCA 2`) that capture **`71.27%`** of the variance.
> **Note:** PCA is used **only for plotting** the 2D scatter chart. The K-Means model itself trains on all 6 scaled features.

---

## 4. Code Walkthrough

### Part A: Training Pipeline (`Retail_Customer_Segmentation_KMeans.ipynb`)

1. **Load & Clean Data**
   - Reads `Wholesale_customers_data.csv` (`440` rows, `8` columns).
   - Selects only the 6 spending columns (`spending_features`), coerces values to numeric, replaces `inf/-inf` with `NaN`, and drops missing rows (`440` valid rows remain, `0` missing, `0` duplicates).

2. **Transform & Scale**
   ```python
   X_log = np.log1p(X)
   scaler = StandardScaler()
   X_scaled = scaler.fit_transform(X_log)
   ```
   > Notice we call `fit_transform` **only on the training data**. When predicting on a new customer later, we must call `scaler.transform` (not `fit_transform`) so the new customer is measured on the exact same scale.

3. **Train Final Model (`K = 3`)**
   ```python
   kmeans = KMeans(
       n_clusters=3,
       init="k-means++",
       n_init=10,
       max_iter=300,
       random_state=42
   )
   cluster_labels = kmeans.fit_predict(X_scaled)
   ```

4. **Interpret the Discovered Segments**
   Cluster IDs (`0`, `1`, `2`) are arbitrary numbers—not rankings. The notebook compares each cluster's average spending against the overall dataset average (`ratio = cluster_profiles / overall_mean`):
   - **Cluster 0 (80 customers):** *Higher spend on: `Detergents_Paper`, `Grocery`, `Milk`* (low `Fresh` and `Frozen`).
   - **Cluster 1 (147 customers):** *High spend across all categories* (above-average spend in every category).
   - **Cluster 2 (213 customers):** *Moderate spend; relatively higher on `Frozen`* (with `Fresh` and `Frozen` near overall average and very low `Milk`, `Grocery`, `Detergents_Paper`).
   - **Channel Sanity Check:** `210` out of `213` customers in Cluster 2 belong to `Channel = 1` (Horeca), while Clusters 0 and 1 are mostly `Channel = 2` (Retail)—confirming the model found real structure without seeing `Channel`.

5. **Save the Model Bundle**
   ```python
   model_bundle = {
       "model": kmeans,
       "scaler": scaler,
       "features": spending_features,
       "log_transform": "numpy.log1p",
       "segment_descriptions": segment_descriptions,
   }
   joblib.dump(model_bundle, "model/retail_customer_segmentation.joblib")
   ```
   Saving the `scaler` and `features` alongside `kmeans` guarantees the web app applies the exact same preprocessing in the exact same column order.

---

### Part B: Web Application (`app.py` & `templates/index.html`)

1. **Startup Loading (`app.py` lines 13–17)**
   Loads `retail_customer_segmentation.joblib` once when the server starts and unpacks `kmeans`, `scaler`, `FEATURES`, and `SEGMENT_DESCRIPTIONS`.

2. **Reversing the Preprocessing for Display (`compute_cluster_profiles`)**
   K-Means stores centroids in *scaled log-space*. To show human-readable spending numbers in the UI, `app.py` reverses both steps:
   ```python
   centers_orig = np.expm1(scaler.inverse_transform(kmeans.cluster_centers_))
   ```
   - `scaler.inverse_transform(...)` undoes `StandardScaler`.
   - `np.expm1(...)` ($e^x - 1$) undoes `np.log1p`.

3. **Input Validation (`parse_spending_inputs`)**
   Checks that every one of the 6 features is present, is a valid finite number, and is non-negative (`>= 0`).

4. **Predicting a Customer's Segment (`predict_segment`)**
   ```python
   input_df = pd.DataFrame([spending])[FEATURES]
   log_transformed = np.log1p(input_df)
   scaled = scaler.transform(log_transformed)
   cluster_id = int(kmeans.predict(scaled)[0])
   ```
   It then compares the user's spending in each category against the predicted cluster's centroid (`customer_pct` and `centroid_pct`) to render the side-by-side comparison bars in `templates/index.html`.

5. **Routes**
   - `GET /` and `POST /`: Renders `templates/index.html` with preset buttons (`Notebook Example`, `High All-Round`, `Retail / Grocery`, `Fresh & Frozen`), the input form, prediction results, and all 3 cluster cards.
   - `POST /api/predict`: Accepts JSON with the 6 spending fields and returns the prediction, description, and comparison data as JSON.

---

## 5. How to Run the Project

### Prerequisites
Install the required Python packages (ideally inside a virtual environment):
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib flask
```

### Option 1: Explore & Retrain in the Notebook
Open `Retail_Customer_Segmentation_KMeans.ipynb` in Jupyter / VS Code and run all cells top-to-bottom. This will regenerate `model/retail_customer_segmentation.joblib`.

### Option 2: Run the Flask Web App
From the `Retail_Customer_Segmentation` directory:
```bash
python app.py
```
Then open **http://127.0.0.1:5000** in your browser.

### Option 3: Test the JSON API with `curl`
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Fresh": 12000, "Milk": 5000, "Grocery": 7000, "Frozen": 1500, "Detergents_Paper": 2500, "Delicassen": 1000}'
```

---

## 6. Limitations to Keep in Mind
- **Small dataset:** Only `440` customers from a single wholesale distributor; patterns may not generalize to other businesses.
- **Soft cluster boundaries:** A silhouette score of `~0.26` indicates clusters overlap somewhat rather than having sharp walls.
- **K-Means assumptions:** K-Means assumes roughly spherical, similarly sized clusters in scaled space and is sensitive to the choice of `K` and feature scaling.
- **Segmentation ≠ Forecasting:** This model groups *current* annual spending profiles; it does not predict future spending or churn.
