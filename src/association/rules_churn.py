from mlxtend.frequent_patterns import apriori, association_rules
from src.association.baskets import build_baskets
from src.config import OUT


def run():
    frequent = apriori(build_baskets(), min_support=0.08, use_colnames=True, max_len=4)
    rules = association_rules(frequent, metric="confidence", min_threshold=0.5)
    rules = rules[rules["consequents"] == frozenset({"Churn"})].sort_values("lift", ascending=False)
    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    cols = ["antecedents", "support", "confidence", "lift"]
    rules[cols].to_csv(OUT / "regles_churn.csv", index=False)
    print(rules[cols].head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    run()