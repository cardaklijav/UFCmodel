# UFC Fight Winner Prediction

Machine learning models that predict the winner of a UFC fight from pre-fight information, with a focus on **data preparation, leakage control and honest evaluation**.

The project has two parts:

1. **Final model**: a Random Forest trained on a public Kaggle dataset of pre-fight statistics (`data/ufc-master.csv`).
2. **Experiment on self-scraped data**: an XGBoost model trained on a dataset I scraped myself from ufcstats.com. It reaches a higher accuracy, but an ablation study shows that this number is most likely inflated by look-ahead bias (see [Findings](#findings)).

## Related repositories

| Repository | Purpose |
|---|---|
| [`ufc_stats`](https://github.com/cardaklijav/ufc_stats) | Scraper that builds the raw dataset from ufcstats.com (Playwright, BeautifulSoup) |
| [`ufc_gui`](https://github.com/cardaklijav/ufc_gui) | Desktop app (CustomTkinter) that loads the final Random Forest and predicts matchups |

The scraped dataset produced by `ufc_stats` is used only for the experiment described below. The final model and the GUI use the Kaggle dataset.

## Results

All numbers are measured on held-out test data.

| Model | Data | Split | Test accuracy | Comment |
|---|---|---|---|---|
| **Random Forest (final)** | Kaggle pre-fight statistics | random, stratified 80/20 | **62.8%** (macro-F1 0.62) | Used by `ufc_gui` |
| Bookmaker odds (benchmark) | Kaggle, same subset | n/a | ~67% | Reference upper bound, includes information the model does not have |
| XGBoost | Self-scraped | chronological 80/20 (last 2,240 fights) | 70.0% (mean of 5 seeds: 69.98%, std 0.21 pp) | **Likely inflated**, see below |
| XGBoost, career statistics removed | Self-scraped | same | **59.0%** (std 0.20 pp) | Ablation |
| Majority-class baseline | Self-scraped | same | 49.1% | |

With 2,240 test fights the 95% confidence interval of an accuracy value is roughly ±2 percentage points. The standard deviations above come from different model seeds only and do not include this sampling uncertainty.

## Findings

**Career statistics in the scraped data are a snapshot taken at scrape time.** Columns such as `SLpM`, `Str. Acc.`, `SApM`, `Str. Def`, `TD Avg.`, `TD Acc.`, `TD Def.` and `Sub. Avg.` come from each fighter's profile page, so for an older fight they include that fight and everything that came after it. Winners tend to have better career numbers partly because they won.

**Ablation.** Removing those eight features drops the XGBoost accuracy from 70.0% to 59.0% (an 11 pp drop, far outside the ±2 pp noise). This is consistent with look-ahead bias. Two more observations point the same way: the 70% model would beat the bookmaker benchmark (~67%) using public statistics only, and the model trained on genuine pre-fight Kaggle data lands at 62.8%.

The drop alone does not prove leakage, because career statistics are also legitimately informative about skill. Together with the snapshot problem it is, however, strong enough that I do not treat 70% as a real estimate of predictive performance.

**Planned fix:** rebuild these statistics cumulatively from each fighter's earlier fights (`expanding` + `shift(1)`). Strike accuracy and defence cannot be rebuilt from the current scrape because attempted strikes are not stored.

## Repository structure

```
UFCmodel/
├── data/
│   ├── datasetVars.txt              # description of the original Kaggle columns
│   ├── ufc-master.csv               # raw Kaggle dataset (see Data sources)
│   ├── ufc_clean_data.csv / .pkl    # cleaned Kaggle dataset used by the final model
│   ├── training_dataset*.csv / .pkl # prepared self-scraped dataset (intermediate and final)
│   └── experiments/                 # layoff-feature experiment
│
├── dataset_cleaning/
│   ├── datasetPrep.ipynb            # Kaggle data: cleaning, feature engineering, EDA
│   └── trainingDatasetPrep.ipynb    # scraped data: parsing, leakage removal, lag features
│
├── model_training/
│   ├── modelFinal.ipynb             # final Random Forest (Kaggle data)
│   ├── modelTesting.ipynb           # experiments: tuning, alternative models, feature tests
│   └── NewModelTesting.ipynb        # XGBoost on scraped data, chronological split, ablation
│
├── models/
│   ├── KaggleModel/                 # final Random Forest, imputer, params, feature list
│   └── scraped_dataset_model/       # experimental XGBoost (xgb_model.pkl)
│
├── requirements.txt
└── README.md
```

## Data sources

- **Kaggle UFC dataset** (`ufc-master.csv`): (https://www.kaggle.com/datasets/valihameed/ufc-stats/data) created by Vali Hameed, used under the dataset's license.
- **Self-scraped dataset**: collected from ufcstats.com with the `ufc_stats` repository. About 11,200 fights, 36 columns.

## Data preparation

**Kaggle data** (`datasetPrep.ipynb`)
- Redundant `R_x` / `B_x` column pairs collapsed into `_dif` columns. The direction (`B - R` or `R - B`) was verified per column, not assumed.
- Categorical variables (`weight_class`, `Stance`, `gender`) encoded with one-hot or binary mapping.
- 26 division-specific rank columns (99% missing each) consolidated into one `rank_dif`. Pound-for-pound ranks turned into binary flags.
- Post-fight columns removed as leakage (`finish`, `finish_round`, `total_fight_time_secs`), together with columns without predictive value.
- Multicollinearity checked with VIF. `win_dif` dropped (VIF > 50).
- Missing values handled with median imputation fitted on the training split only, plus `was_missing` indicator columns.

**Scraped data** (`trainingDatasetPrep.ipynb`)
- Raw strings parsed (percentages, height, reach, weight, dates from event names).
- Post-fight columns removed (`Round`, `Method`, `Time`, and per-fight strike, takedown and submission counts).
- Age computed at fight date. Lag features (`days_since_last_fight`, `prev_fight_won`) built with `groupby` + `shift(1)`, so they use earlier fights only.
- Dataset reshaped to one row per fighter per fight, then back to 11,200 rows with an assertion. Differential features built (fighter minus opponent). Debut indicators added.

## Model details

**Final model.** `RandomForestClassifier`, tuned with `RandomizedSearchCV` (50 iterations, 5-fold, `scoring="f1_macro"` because Red wins about 58% of fights).

| Metric (test set) | Value |
|---|---|
| Accuracy | 0.628 |
| F1 macro | 0.62 |
| Recall, Red | 0.69 |
| Recall, Blue | 0.54 |

**Tested but not included**
- XGBoost: similar to Random Forest (~62%), no clear advantage.
- Voting and stacking (RF + XGBoost): no improvement, the models make similar errors.
- Mirroring augmentation: no change, the Red/Blue imbalance reflects the data, not model bias.
- Layoff feature (`days_since_last_fight`): used by the model but did not improve accuracy.
- Threshold tuning: the default 0.5 was at or near optimal.

Details and code: `model_training/modelTesting.ipynb`.

## Known limitations

- The self-scraped dataset contains scrape-time career statistics. Its 70% result should not be read as real predictive performance (see Findings).
- The Kaggle model was evaluated on a random split, not a chronological one, so it may be slightly optimistic for future fights.
- In `trainingDatasetPrep.ipynb` the median imputer is fitted on the whole dataset before the train/test split. The effect is small, but a `Pipeline` fitted on the training split would be cleaner.
- Models for the scraped data were compared on the test set during development, so its numbers are not a fully untouched estimate.
- Weight class for the scraped data is derived from each fighter's current profile weight, not the weight class of the fight.
- "Debut" means the first fight in this dataset, not necessarily the first professional fight.
- The two models use different datasets, splits and tuning metrics, so they are not directly comparable.
- Pickled models depend on the scikit-learn and XGBoost versions in `requirements.txt`.
- Pickled datasets should be written with the pandas version in `requirements.txt`. A `.pkl` written with pandas 3 cannot be read with pandas 2.

## Reproducing

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Developed with Python 3.14. Run `dataset_cleaning/datasetPrep.ipynb`, then `model_training/modelFinal.ipynb` for the final model. For the experiment run `dataset_cleaning/trainingDatasetPrep.ipynb`, then `model_training/NewModelTesting.ipynb`. The last cell of that notebook runs the ablation.

## Possible next steps

- Rebuild point-in-time career statistics from earlier fights and re-evaluate on a chronological split.
- Evaluate the Kaggle model on a chronological split as well.
- Add confidence intervals for all reported accuracies.
- Finer-grained layoff feature that weights the length of the previous fight.
