from mlxtend.frequent_patterns import apriori, association_rules
from src.association.baskets import build_baskets
from src.config import OUT, SERVICES


def run():
    frequent = apriori(build_baskets()[SERVICES], min_support=0.15, use_colnames=True, max_len=3)
    rules = association_rules(frequent, metric="confidence", min_threshold=0.6)
    rules = rules.sort_values("lift", ascending=False)
    for col in ["antecedents", "consequents"]:
        rules[col] = rules[col].apply(lambda s: ", ".join(sorted(s)))
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    rules[cols].to_csv(OUT / "regles_services.csv", index=False)
    print(rules[cols].head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    run()