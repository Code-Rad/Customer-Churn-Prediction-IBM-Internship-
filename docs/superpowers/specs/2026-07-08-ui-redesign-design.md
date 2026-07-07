# CHURN·AI — UI/UX Redesign Design Spec

> Approved design. Implementation begins after writing-plans skill produces a plan.
> Date: 2026-07-08

---

## Background

The existing dashboard uses a dark navy background (#080D1A) with generic blue accents — patterns that immediately read as "AI-generated" to any professional looking at a production analytics tool. The goal is a complete platform redesign that matches what real B2B analytics products (DataRobot, Amplitude, Mixpanel, Stripe) actually look like: light, precise, warm.

---

## Design Decision (Final — No Further Options)

**Professional Light** — warm white background with deep indigo accent.

This is the pattern used by every serious B2B analytics platform. Dark themes are for developer tools and code editors. Customer-facing analytics dashboards are light.

---

## Design System

### Color Tokens

```css
--bg:     #F9F8F6;  /* barely warm off-white — the page background */
--s1:     #FFFFFF;  /* pure white — cards, nav bar */
--s2:     #F4F2EE;  /* warm light gray — secondary surfaces, table header */
--s3:     #EDE9E4;  /* warm mid-gray — hover states, active backgrounds */
--bd:     #E8E4DF;  /* border — primary divider color */
--bd2:    #D8D2CC;  /* border — stronger dividers */

--t1:     #1A1614;  /* warm near-black — headlines, KPI values */
--t2:     #6B6560;  /* warm medium gray — body text, table rows */
--t3:     #9C9690;  /* warm light gray — labels, subtitles, metadata */
--t4:     #C8C4BC;  /* warm pale gray — placeholder, disabled */

--acc:    #4338CA;  /* deep indigo — NOT Tailwind blue-500, not #3B82F6 */
--acc-lo: rgba(67,56,202,.07);   /* indigo tint — nav active bg, chip active bg */
--acc-md: rgba(67,56,202,.14);   /* indigo tint — borders on indigo elements */
--acc-hi: rgba(67,56,202,.22);   /* indigo tint — hover states */

--crit:   #DC2626;  /* red — Critical tier */
--high:   #D97706;  /* amber — High tier */
--med:    #4338CA;  /* indigo — Medium tier (matches accent) */
--low:    #059669;  /* emerald — Low tier */

/* Tier tint backgrounds (8% opacity) */
--crit-lo: rgba(220,38,38,.08);
--high-lo: rgba(217,119,6,.08);
--med-lo:  rgba(67,56,202,.08);
--low-lo:  rgba(5,150,105,.08);
```

### Typography

- **Font**: Inter (Google Fonts) — weights 300, 400, 500, 600, 700, 800, 900
- **Base size**: 13px root (html { font-size: 13px })
- **Line height**: 1.5 default
- **Font smoothing**: antialiased (WebKit + Mozilla)
- **Number rendering**: font-variant-numeric: tabular-nums on all data cells

| Role | Size | Weight | Case | Letter-spacing |
|---|---|---|---|---|
| Page title | 22px | 800 | normal | -0.025em |
| Card section label | 11px | 700 | UPPERCASE | 0.10em |
| KPI label | 10.5px | 600 | UPPERCASE | 0.09em |
| KPI value | 28px | 800 | normal | -0.03em |
| Table header | 10.5px | 700 | UPPERCASE | 0.09em |
| Body / table row | 13px | 400-500 | normal | 0 |
| Navigation tab | 13px | 500-600 | normal | 0 |
| Button | 12.5px | 600 | normal | 0 |
| Meta / subtitle | 12-12.5px | 400 | normal | 0 |
| Tag / pill | 10px | 700 | UPPERCASE | 0.04-0.06em |

### Component Geometry

- **Border-radius**: 10px cards, 8px insight items, 7px buttons/inputs, 6px small chips, 20px pills/tags
- **Card shadow**: `0 1px 3px rgba(26,22,20,.04)` — barely perceptible depth, not floating
- **KPI card shadow**: `0 1px 3px rgba(26,22,20,.05)`
- **No colored top borders on KPI cards** — this is an AI cliché, explicitly banned
- **No gradient fills anywhere** — all bars use solid colors only
- **No donut charts** — risk distribution uses a horizontal bar list

### What's Explicitly Banned (AI Fingerprints)

1. Dark navy page background (#080D1A, #0D1117 etc.)
2. Generic Tailwind blue-500 (#3B82F6) as accent
3. Colored top border on KPI cards
4. Left-border stripe on insight/alert cards (use tinted background instead)
5. Gradient fills on any bar chart
6. Identical border-radius on everything (buttons, cards, pills should differ)
7. 0.63rem / 10px uppercase labels in a Streamlit-default style

---

## Navigation

**Top navigation bar** — sticky, 56px tall, white background, 1px bottom border.

Structure (left to right):
- **Brand mark**: `CHURN·AI` — 13px, weight 900, letter-spacing 0.16em. The `·AI` portion in `--acc` color.
- **Navigation tabs**: Dashboard · Customers · Segments · Models · Analyse
  - Active tab: `--acc` text color, 2px bottom border in `--acc`
  - Inactive: `--t3` color, transparent border
  - "Segments" tab gets a `NEW` badge (indigo pill, 9px, weight 800)
- **Right side**: dataset name chip, DEMO pill (indigo tint bg), green status dot + "Live" label

---

## Page Architectures

### Page 1: Dashboard

**Purpose**: Executive overview. First page anyone sees. Answers "what's happening with our churn right now?"

**Layout**:
1. Page header (title + subtitle + Export/Refresh buttons)
2. KPI strip — 5 columns:
   - Total Customers (plain number)
   - Churn Risk Score (avg probability, indigo colored)
   - Immediate Action Needed (Critical count, red)
   - Revenue at Risk (dollar amount, amber)
   - Best Model AUC (0-1 score, plain)
3. Two-column grid (60/40):
   - Left: Risk Distribution card (horizontal bar list — NOT donut)
   - Right: AI Priority Actions card (3 insight cards, tinted background)
4. Full-width: Customer Risk Overview table (top 10 customers, filterable)
5. Two-column grid (50/50):
   - Left: Global SHAP Feature Importance (horizontal bars, solid colors)
   - Right: Model Performance Summary (AUC + tier accuracy stats)

**Risk Distribution Card**: Shows 4 tiers as stacked rows with:
- 9×9 rounded-square color dot
- Tier name (Critical / High / Medium / Low)
- Thin horizontal track bar (120px wide, 5px tall, solid fill — no gradient)
- Customer count (bold)
- Percentage (muted)

**Insight Cards**: Tinted background (e.g., `--crit-lo`) + matching border, emoji icon, bold title, body text, action tag pill. No left-side colored border stripe.

**SHAP Bars**: Right-aligned feature name labels → thin bar track → value. Solid fill colors — red for top driver, graded indigo for lower drivers.

---

### Page 2: Customers

**Purpose**: Full customer list with filtering, search, and individual deep-dive.

**Layout**:
1. Page header (title + subtitle + Download CSV / Score New buttons)
2. Filter bar: tier chips (All / Critical / High / Medium / Low) + search input + separator
3. Customer table (sortable columns):
   - Customer ID (monospace font)
   - Tenure (months)
   - Monthly Charges ($)
   - Contract type
   - Churn Probability (mini bar + numeric value)
   - Risk Tier (pill badge)
   - Action (View Details link)
4. Table footer: showing N of M customers
5. Customer Detail Panel (appears when "View Details" clicked):
   - Customer header: ID + tier pill + probability
   - Profile stats row: tenure / monthly charge / contract / lifetime value
   - SHAP Waterfall: top 7 factors pushing toward/away from churn (red positive, green negative bars)
   - Personalized Recommendation card (tinted background, specific action)

**Tier Pills**:
- Critical: red tint bg, red text, red border
- High: amber tint bg, amber text, amber border
- Medium: indigo tint bg, indigo text, indigo border
- Low: green tint bg, green text, green border

---

### Page 3: Segments (NEW)

**Purpose**: Cluster-level view. Groups customers by behavior, not just risk tier. Answers "who are these at-risk customers and why are they churning differently?"

**Layout**:
1. Page header (title + subtitle + Recompute Segments button)
2. KPI strip — 4 columns:
   - Total Segments
   - Avg Segment Size
   - Highest Risk Segment (name + %)
   - Potential Retention Revenue
3. Segment cards grid (2 columns): one card per segment showing:
   - Segment name (e.g., "Long-Tenure Upgraders at Risk")
   - Customer count + % of total
   - Avg churn probability with risk tier pill
   - Top 3 defining characteristics (label + value)
   - Suggested action text
4. Full-width: Segment Comparison table
   - Columns: Segment · Customers · Avg Prob · Avg Tenure · Avg Charges · Primary Driver · Recommended Action

**Note on implementation**: Segments are computed via k-means or DBSCAN on the test set feature matrix post-pipeline. This is a dashboard-side computation — does not affect the ML pipeline. Segment labels are human-readable (auto-generated from dominant feature values, not "Cluster 0").

---

### Page 4: Models

**Purpose**: Technical deep-dive for IBM evaluators and ML practitioners. Shows all 8 models side-by-side.

**Layout**:
1. Page header (title + subtitle + Download Report button)
2. KPI strip — 4 columns:
   - Best Model (name)
   - Best AUC (value, indigo)
   - Models Evaluated (count)
   - Training Rows (count)
3. Full-width: Model Leaderboard table
   - Columns: Rank · Model · AUC · KS Stat · F1 · Precision · Recall · Brier Score · Status badge
   - Status: "Best" (indigo), "Calibrated" (green), "Tuned" (amber)
4. Two-column grid:
   - Left: ROC Curves (all 8 models, thin lines, each in its own color, legend)
   - Right: Model Accuracy Breakdown (precision/recall/F1 stacked horizontal bars per model)
5. Full-width: Calibration Quality card
   - Shows calibration gap: raw vs calibrated predicted probability curves
   - Interpreted as: "Calibration gap reduced from ~12% to 0.69%"
6. Two-column grid:
   - Left: Feature Importance Comparison (top 10 SHAP drivers)
   - Right: Benchmark Context card ("AUC 0.8442 is top-quartile for telecom churn prediction. Industry median: 0.72-0.78")

---

### Page 5: Analyse

**Purpose**: The operational core. Upload any CSV → train → get predictions. Also works as demo mode.

**Layout**:
1. Page header (title + subtitle)
2. Upload zone or Demo button:
   - Dashed border upload zone (no fill — just border)
   - "Try Demo" secondary button below
3. After upload/demo: Dataset Profile card
   - Grid: rows detected / churn column auto-found / churn rate / ID column / mode selector (Quick / Deep)
   - Column detection preview: small table of column → detected type
4. Training Progress (while running):
   - Per-model progress rows with live AUC updates
   - Overall progress bar
5. After training: full results (same as Dashboard but session-specific)
6. Score New Customers section (below results):
   - Upload CSV zone for new customers
   - Scored predictions table

---

## Streamlit Implementation Approach

### CSS Delivery

All custom CSS lives in `dashboard/styles.py` as a `get_css()` function returning a string injected via `st.markdown(..., unsafe_allow_html=True)`.

The current `get_css()` must be replaced wholesale. The new version implements every token and component from this spec.

### File Changes Required

| File | Change |
|---|---|
| `dashboard/styles.py` | Complete rewrite — new design tokens, Inter font, all components |
| `dashboard/app.py` | Navigation structure, top bar layout, tab labels |
| `dashboard/pages/_1_analyse.py` | Content restructure to match Page 5 spec |
| `dashboard/pages/_2_model_performance.py` | Content restructure to match Page 4 spec |
| `dashboard/pages/_3_segments.py` | New file — Page 3 (Segments) |

### Streamlit Constraints and Workarounds

- Streamlit's sidebar is hidden (or minimized) — navigation lives in the top nav via `st.markdown` with JavaScript tab-switching where possible, or via Streamlit's native `st.tabs()`
- KPI strips use `st.columns()` with custom CSS classes applied to the container div
- All charts use Plotly with `chart_layout()` styling function in `styles.py` — white background, Inter font, no gridlines on categorical axes
- Tables use either `st.dataframe()` with column configuration, or custom HTML tables for full visual control
- Color tokens injected as CSS custom properties in `<style>` block so Plotly colors can reference them

### Human-Readable Feature Names

A `_fmt_feat(col_name)` function is added to `styles.py` and used everywhere SHAP feature names appear:

```python
_FEAT_MAP = {
    "tenure": "Customer Tenure",
    "MonthlyCharges": "Monthly Charges",
    "TotalCharges": "Total Charges",
    "Contract_Month-to-month": "Month-to-Month Contract",
    "InternetService_Fiber optic": "Fiber Optic Service",
    "OnlineSecurity_No": "No Online Security",
    "TechSupport_No": "No Tech Support",
    "PaymentMethod_Electronic check": "Electronic Check Payment",
    "MonthlyCharges__spend_per_tenure": "Spend per Tenure Month",
    # ... extended list in implementation
}

def _fmt_feat(col: str) -> str:
    if col in _FEAT_MAP:
        return _FEAT_MAP[col]
    return col.replace("_", " ").replace("__", " / ").title()
```

---

## Segments Page — Technical Design

The Segments page requires a clustering step that runs on the preprocessed test-set feature matrix (`X_test` after preprocessing + feature selection). This is computed in the dashboard at session load time, not in the ML pipeline.

**Approach**:
1. Load `X_test` numpy array from session artifacts
2. Standardize features (StandardScaler, fit on X_test only)
3. k-means with k=4 (configurable, defaulting to min(4, n_customers//50))
4. For each cluster: compute mean churn probability, dominant feature values
5. Generate human-readable segment names from top 2 dominant features
6. Cache result in `st.session_state` — recompute only on button press

**Segment card naming examples**:
- Cluster with high tenure + fiber optic → "Long-Tenure Fiber Customers"
- Cluster with month-to-month + high charges → "High-Spend Monthly Subscribers"
- Cluster with low tenure + no online security → "New Customers: Unprotected"

---

## What Does NOT Change

- ML pipeline (`src/` directory) — untouched
- Data artifacts in `data/demo/` — untouched
- `config/config.yaml` — untouched
- Tests in `tests/` — untouched (except any that reference specific CSS strings, which would need updating)
- All business logic in `dashboard/data_loader.py` — untouched

---

## Self-Review Checklist

- [x] No TBD or TODO sections
- [x] Color tokens fully specified with exact hex values
- [x] Typography fully specified with exact sizes and weights
- [x] All 5 pages described with layout and component detail
- [x] Implementation approach covers Streamlit constraints
- [x] Human-readable feature names addressed
- [x] Segments page has technical implementation approach
- [x] What changes and what doesn't is explicitly listed
- [x] All banned AI fingerprints listed explicitly
