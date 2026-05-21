# Methodology

## Objective

The objective is to evaluate whether a lightweight distributed-learning strategy can produce useful procurement risk scores when procurement records are partitioned across regional nodes.

The project asks one focused question: can locally trained procurement risk models be combined into an aggregated risk score that is competitive with a centralized model trained on pooled synthetic data?

## Synthetic data design

The synthetic dataset represents procurement records from multiple regional purchasing nodes. Each record includes:

- Region identifier.
- Supplier identifier.
- Procurement category.
- Procurement procedure type.
- Estimated contract value.
- Number of bidders.
- Bid spread.
- Award delay in days.
- Number of contract modifications.
- Supplier prior awards.
- Synthetic binary risk label.

The risk label is generated from a probabilistic process. Higher risk probability is associated with patterns such as single-source procedures, emergency procedures, low bidder competition, repeated contract modifications, higher contract values, and supplier history risk. Random noise is included to avoid making the task deterministic.

## Models

### Majority baseline

The majority baseline predicts the most common training label. It provides a minimal benchmark and checks whether more sophisticated methods improve beyond a trivial classifier.

### Centralized logistic regression

The centralized model pools all training records and fits a single logistic regression classifier. It is included as a familiar benchmark rather than as the main research contribution.

### Distributed weighted node model

The distributed model simulates regional computation:

1. Split the training data by region.
2. Train one logistic regression model per regional node.
3. Evaluate each local model on a held-out local validation split.
4. Convert validation average precision and local sample size into aggregation weights.
5. Score test records using a weighted average of local model probabilities.

This design is intentionally lightweight. It demonstrates distributed-computing logic without requiring a cluster, message queue, or heavy federated-learning framework.

## Evaluation metrics

The experiment reports:

- Accuracy.
- Precision.
- Recall.
- F1 score.
- ROC-AUC.
- Average precision.

Average precision is included because risk-flagging tasks often involve class imbalance and ranked review lists.

## Reproducibility

The experiment uses a fixed random seed. Running the following command regenerates the synthetic data, trains all models, saves metrics, and creates a comparison chart:

```bash
python experiments/run_experiment.py
```

Outputs are written to:

- `data/synthetic_procurement.csv`
- `outputs/metrics.csv`
- `outputs/metric_comparison.png`
