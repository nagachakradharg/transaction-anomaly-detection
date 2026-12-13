"""Stage 2 model: LightGBM fraud classifier."""
import lightgbm as lgb

SEED = 7
LGB_PARAMS = dict(
    objective="binary", metric="average_precision", learning_rate=0.05, num_leaves=255, min_child_samples=100,
    feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    n_estimators=3000, random_state=SEED, verbose=-1, n_jobs=-1,
)


def fit_lgbm(xtr, ytr, xva, yva, params=None, w=None, w_va=None) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**{**LGB_PARAMS, **(params or {})})
    model.fit(
        xtr, ytr, sample_weight=w, eval_set=[(xva, yva)],
        eval_sample_weight=None if w_va is None else [w_va],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    return model
