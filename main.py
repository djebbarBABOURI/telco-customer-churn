
from src.analysis import eda_categories, eda_numeric, eda_target

from src.classification import (
    clf_compare,
    clf_evaluate,
    clf_threshold,
    clf_tune,
    explain
)

from src.regression import reg_compare, reg_evaluate

from src.anomalies import anomaly_billing, anomaly_profiles

from src.clustering import cluster_profiles, cluster_select

from src.association import rules_churn, rules_services

from src.retention import prioritize

from src.explainability import shap_analysis

STEPS = [
    eda_target,
    eda_categories,
    eda_numeric,
    clf_compare,
    clf_tune,
    clf_evaluate,
    clf_threshold,
    explain,
    shap_analysis,
    reg_compare,
    reg_evaluate,
    anomaly_profiles,
    anomaly_billing,
    cluster_select,
    cluster_profiles,
    rules_services,
    rules_churn,
    prioritize
]


if __name__ == "__main__":
    for step in STEPS:
        print(f"\n=== {step.__name__} ===")
        step.run()
