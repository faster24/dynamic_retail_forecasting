"""Builds ICT336_130_Notebook.ipynb (self-contained, Colab-friendly). Run, then execute with nbconvert:

uv run python submission/build_notebook.py
uv run jupyter nbconvert --to notebook --execute --inplace submission/ICT336_130_Notebook.ipynb
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# ICT336 Milestone 2: Walmart weekly sales forecasting
**Team Fight Club** · Section 130 · Members: Student A, Student B, Student C

Goal: forecast `Weekly_Sales` for every store × department one week ahead, and compare models against a
baseline with 5-fold time-series cross-validation.

**Main metric: WMAE** (weighted mean absolute error, the Kaggle metric): holiday weeks count 5×, because
mistakes in holiday weeks cost the most.

Data: [Walmart Recruiting – Store Sales Forecasting (Kaggle)](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data).
In Colab, upload `train.csv`, `stores.csv` and `features.csv` to the session before running."""),
    code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
DATA = next(p for p in [Path('data/raw'), Path('../data/raw'), Path('.')] if (p / 'train.csv').exists())
train = pd.read_csv(DATA / 'train.csv', parse_dates=['Date'])
stores = pd.read_csv(DATA / 'stores.csv')
features = pd.read_csv(DATA / 'features.csv', parse_dates=['Date'])
print(train.shape, stores.shape, features.shape)
train.head()"""),
    md("## 1. Data cleaning"),
    code("""MARKDOWNS = [f'MarkDown{i}' for i in range(1, 6)]
print('missing values in train:', train.isna().sum().sum())
print('negative Weekly_Sales rows (returns):', (train.Weekly_Sales < 0).sum())
print('negative markdown values:', int((features[MARKDOWNS] < 0).sum().sum()))
print('share of features rows with no markdown data:', round(features[MARKDOWNS].isna().all(axis=1).mean(), 3))

# Full weekly grid per store x dept, so a 1-row shift is exactly a 1-week lag.
dates = pd.DatetimeIndex(sorted(train.Date.unique()))
grid = train[['Store', 'Dept']].drop_duplicates().merge(pd.DataFrame({'Date': dates}), how='cross')
df = grid.merge(train[['Store', 'Dept', 'Date', 'Weekly_Sales']], on=['Store', 'Dept', 'Date'], how='left')
f = features[['Store', 'Date', 'IsHoliday', *MARKDOWNS]].copy()
f['md_available'] = f[MARKDOWNS].notna().any(axis=1).astype(int)
f[MARKDOWNS] = f[MARKDOWNS].fillna(0).clip(lower=0)   # no markdown = 0; clip the few negative values
f['md_total'] = f[MARKDOWNS].sum(axis=1)
df = df.merge(f, on=['Store', 'Date'], how='left').merge(stores, on='Store', how='left')
assert df.IsHoliday.notna().all() and df.Size.notna().all()
df['IsHoliday'] = df.IsHoliday.astype(int)
df['y'] = df.Weekly_Sales.clip(lower=0)               # training target: returns clipped to 0
df = df.sort_values(['Store', 'Dept', 'Date']).reset_index(drop=True)
print('grid rows:', len(df), '| filler weeks (no sales recorded):', df.Weekly_Sales.isna().sum())"""),
    md("## 2. Exploratory data analysis"),
    code("""w = train.groupby('Date').agg(sales=('Weekly_Sales', 'sum'), hol=('IsHoliday', 'max'))
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(w.index, w.sales / 1e6, lw=1.2)
ax.scatter(w.index[w.hol], w.sales[w.hol] / 1e6, color='crimson', zorder=3, label='holiday week')
ax.set_ylabel('Total weekly sales ($M)'); ax.set_title('Figure 1. Total weekly sales'); ax.legend(); plt.show()"""),
    md("**Figure 1** shows that sales are flat most of the year with sharp spikes at Thanksgiving and Christmas, so holiday weeks need special care."),
    code("""t = w.reset_index().assign(week=lambda d: d.Date.dt.isocalendar().week, year=lambda d: d.Date.dt.year)
fig, ax = plt.subplots(figsize=(12, 3.5))
for y, g in t.groupby('year'):
    ax.plot(g.week, g.sales / 1e6, label=str(y))
ax.set_xlabel('ISO week of year'); ax.set_ylabel('$M'); ax.set_title('Figure 2. Seasonality by year'); ax.legend(); plt.show()"""),
    md("**Figure 2** shows the same seasonal shape every year, which is why sales from 52 weeks ago (`lag_52`) is a useful feature."),
    code("""s = train.merge(stores, on='Store').groupby(['Store', 'Type']).Weekly_Sales.mean().reset_index()
fig, ax = plt.subplots(figsize=(6, 3.5))
s.boxplot(column='Weekly_Sales', by='Type', ax=ax)
ax.set_title('Figure 3. Mean weekly sales per store-dept, by store type'); plt.suptitle(''); ax.set_ylabel('$'); plt.show()"""),
    md("**Figure 3** shows that Type A stores sell much more than Type C stores, so error in dollars is not comparable across types; the fairness check later normalises by sales."),
    code("""fm = features[features.Date <= train.Date.max()]
fig, ax = plt.subplots(figsize=(12, 3))
fm.groupby('Date')[MARKDOWNS].apply(lambda x: x.notna().mean()).plot(ax=ax)
ax.set_ylabel('share of stores'); ax.set_title('Figure 4. Markdown data availability'); plt.show()"""),
    md("**Figure 4** shows markdown (promotion) data only exists from November 2011, so models also get an `md_available` flag instead of treating missing as a real zero."),
    md("""## 3. Leakage check
Rule: a feature is allowed only if it is **known at the moment of prediction** (before the target week's sales are recorded)."""),
    code("""leak = pd.DataFrame([
    ('Weekly_Sales (same week)', 'removed', 'It is the target; only past weeks are used, through lags.'),
    ('Temperature', 'removed', 'Actual weather is only known after the week has happened.'),
    ('Fuel_Price', 'removed', 'Actual weekly price is only known after the week.'),
    ('CPI', 'removed', 'Published monthly with a delay, so not known for the target week.'),
    ('Unemployment', 'removed', 'Published quarterly with a delay.'),
    ('MarkDown1-5, md_total, md_available', 'kept', 'Promotions are planned in advance.'),
    ('IsHoliday, holiday features, week/month/year', 'kept', 'Calendar is known in advance.'),
    ('Store, Dept, Type, Size', 'kept', 'Fixed store facts.'),
    ('lag_1/2/4/52, rolling mean/std', 'kept', 'Built only from weeks before the target week (shift >= 1).'),
], columns=['Column', 'Decision', 'Reason'])
leak"""),
    md("## 4. Features"),
    code("""HOLIDAYS = {
    'superbowl': ['2009-02-13', '2010-02-12', '2011-02-11', '2012-02-10', '2013-02-08'],
    'labor': ['2009-09-11', '2010-09-10', '2011-09-09', '2012-09-07', '2013-09-06'],
    'thanksgiving': ['2009-11-27', '2010-11-26', '2011-11-25', '2012-11-23', '2013-11-29'],
    'xmas': ['2009-12-31', '2010-12-31', '2011-12-30', '2012-12-28', '2013-12-27'],
}
g = df.groupby(['Store', 'Dept'], sort=False)['y']
for k in [1, 2, 4, 52]:
    df[f'lag_{k}'] = g.shift(k)
prev = df.groupby(['Store', 'Dept'], sort=False)['lag_1']
for win in [4, 12]:
    df[f'roll_mean_{win}'] = prev.transform(lambda s: s.rolling(win, min_periods=1).mean())
    df[f'roll_std_{win}'] = prev.transform(lambda s: s.rolling(win, min_periods=2).std())
df['week'] = df.Date.dt.isocalendar().week.astype(int)
df['month'], df['year'] = df.Date.dt.month, df.Date.dt.year
d = df.Date.values
for name, days in HOLIDAYS.items():
    h = pd.DatetimeIndex(days).values
    nxt = h[np.minimum(np.searchsorted(h, d), len(h) - 1)]
    prv = h[np.maximum(np.searchsorted(h, d, side='right') - 1, 0)]
    df[f'weeks_to_{name}'] = (nxt - d) // np.timedelta64(7, 'D')
    df[f'weeks_since_{name}'] = (d - prv) // np.timedelta64(7, 'D')

# Leakage self-check: lag_1 must equal last week's (clipped) sales of the same series.
chk = df[(df.Store == 1) & (df.Dept == 1)]
assert np.allclose(chk.lag_1.iloc[1:].values, chk.y.iloc[:-1].values)

data = df[df.Weekly_Sales.notna()].reset_index(drop=True)   # drop grid filler weeks
NUM = ([f'lag_{k}' for k in [1, 2, 4, 52]] + [f'roll_{s}_{w}' for w in [4, 12] for s in ('mean', 'std')]
       + ['week', 'month', 'year', 'IsHoliday'] + [f'weeks_{x}_{h}' for x in ('to', 'since') for h in HOLIDAYS]
       + MARKDOWNS + ['md_total', 'md_available', 'Store', 'Dept', 'Size'])
CAT = ['Type']
print('rows:', len(data), '| features:', len(NUM) + len(CAT))"""),
    md("""## 5. Models in scikit-learn Pipelines
Preprocessing (median imputation + scaling for numbers, one-hot for store type) sits **inside** each pipeline,
so it is fitted on the training folds only. Holiday weeks get sample weight 5, matching WMAE."""),
    code("""def wmae(y, yhat, holiday):
    w = np.where(np.asarray(holiday, bool), 5.0, 1.0)
    return float(np.sum(w * np.abs(np.asarray(y) - np.asarray(yhat))) / np.sum(w))

def make(model):
    pre = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)), ('scale', StandardScaler())]), NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT),
    ])
    return Pipeline([('prep', pre), ('model', model)])

# XGBoost settings come from our Optuna tuning run (outputs/best_params.json, 8 trials).
MODELS = {
    'Dummy (median)': make(DummyRegressor(strategy='median')),
    'Linear Regression': make(LinearRegression()),
    'Random Forest': make(RandomForestRegressor(n_estimators=100, max_features=0.5, min_samples_leaf=5,
                                                max_samples=0.3, n_jobs=-1, random_state=RANDOM_STATE)),
    'XGBoost': make(XGBRegressor(objective='reg:absoluteerror', tree_method='hist', n_estimators=838,
                                 learning_rate=0.0711, max_depth=12, min_child_weight=17.5, subsample=0.839,
                                 colsample_bytree=0.578, n_jobs=-1, random_state=RANDOM_STATE)),
}
MODELS['XGBoost']   # preprocessing + model in one Pipeline"""),
    md("""## 6. 5-fold time-series cross-validation
The last 12 weeks are kept aside as a holdout. The earlier weeks are split with `TimeSeriesSplit(n_splits=5)`:
each fold trains on the past and validates on the next block of weeks. A shuffled `KFold` would train on
future weeks, so it would leak. "Naive: last week" (predict last week's sales) is added as a second baseline
for the success criterion; it needs no fitting."""),
    code("""HOLDOUT_START = dates[-12]
cv_data = data[data.Date < HOLDOUT_START]
weeks = np.array(sorted(cv_data.Date.unique()))
rows = []
for fold, (tr_w, va_w) in enumerate(TimeSeriesSplit(n_splits=5).split(weeks), 1):
    tr, va = cv_data[cv_data.Date.isin(weeks[tr_w])], cv_data[cv_data.Date.isin(weeks[va_w])]
    for name, pipe in MODELS.items():
        pipe.fit(tr[NUM + CAT], tr.y, model__sample_weight=np.where(tr.IsHoliday == 1, 5.0, 1.0))
        p = pipe.predict(va[NUM + CAT])
        rows.append((name, fold, wmae(va.Weekly_Sales, p, va.IsHoliday), np.mean(np.abs(va.Weekly_Sales - p))))
    naive = va.lag_1.fillna(va.roll_mean_4).fillna(0)
    rows.append(('Naive: last week', fold, wmae(va.Weekly_Sales, naive, va.IsHoliday), np.mean(np.abs(va.Weekly_Sales - naive))))
    print(f'fold {fold}: train {len(tr_w)} weeks, validate {len(va_w)} weeks ({weeks[va_w[0]]:%Y-%m-%d} .. {weeks[va_w[-1]]:%Y-%m-%d})')
cv = pd.DataFrame(rows, columns=['model', 'fold', 'WMAE', 'MAE'])"""),
    code("""table = cv.groupby('model').agg(WMAE_mean=('WMAE', 'mean'), WMAE_std=('WMAE', 'std'), MAE_mean=('MAE', 'mean')).sort_values('WMAE_mean')
print('Main metric: WMAE (lower is better), mean over 5 time-series folds')
table.round(0)"""),
    code("""best = table.index[0]
naive_best = table.loc[['Naive: last week', 'Dummy (median)'], 'WMAE_mean'].min()
gain = 1 - table.loc[best, 'WMAE_mean'] / naive_best
print(f'Best model: {best}. WMAE {gain:.1%} lower than the best baseline.')
print('Success criterion (>= 10% lower WMAE than the best naive baseline):', 'MET' if gain >= 0.10 else 'NOT MET')"""),
    md("## 7. Holdout: last 12 weeks"),
    code("""tr, ho = data[data.Date < HOLDOUT_START], data[data.Date >= HOLDOUT_START].copy()
final = MODELS[best].fit(tr[NUM + CAT], tr.y, model__sample_weight=np.where(tr.IsHoliday == 1, 5.0, 1.0))
ho['pred'] = final.predict(ho[NUM + CAT])
naive_ho = ho.lag_1.fillna(ho.roll_mean_4).fillna(0)
print(f'Holdout {ho.Date.min():%Y-%m-%d} .. {ho.Date.max():%Y-%m-%d}')
print(f'{best} WMAE: {wmae(ho.Weekly_Sales, ho.pred, ho.IsHoliday):,.0f} | Naive last week WMAE: {wmae(ho.Weekly_Sales, naive_ho, ho.IsHoliday):,.0f}')"""),
    md("""## 8. Ethics check: fairness across store types
**Metric:** normalised WMAE = WMAE ÷ mean weekly sales of the group (error as a share of typical sales).
Raw dollar error would always look worse for big stores, so we normalise.
**Groups:** store Type A, B and C. **Disparity ratio** = worst group ÷ best group (1.0 = equal)."""),
    code("""fair = pd.DataFrame([
    {'Type': t, 'rows': len(g), 'mean_sales': g.Weekly_Sales.mean(),
     'WMAE': wmae(g.Weekly_Sales, g.pred, g.IsHoliday)}
    for t, g in ho.groupby('Type')
]).assign(normalised_WMAE=lambda d: d.WMAE / d.mean_sales)
ratio = fair.normalised_WMAE.max() / fair.normalised_WMAE.min()
print(f'Disparity ratio (worst / best normalised WMAE): {ratio:.2f}')
fair.round(3)"""),
    md("""## 9. Privacy checklist

| Check | Result |
|---|---|
| Personal data about individuals? | **No.** Rows are store × department × week sales totals. |
| Direct identifiers (names, IDs, phones, emails)? | **None.** |
| Quasi-identifiers? | Store numbers are anonymised (1–45); no location or city. |
| Sensitive attributes? | None. |
| Source and licence | Public Kaggle competition data, used under the competition rules for education. |
| Re-identification risk | Low: aggregated business data, no people. |
| Storage and sharing | Raw CSVs kept locally and not re-uploaded; only aggregated results are published on the website. |"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("ICT336_130_Notebook.ipynb"))
