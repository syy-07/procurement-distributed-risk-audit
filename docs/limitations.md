# Limitations

This project is intentionally narrow and should be interpreted as a research prototype.

## Synthetic data

The data are synthetic. They are designed to resemble common procurement analytics variables, but they do not represent real agencies, suppliers, contracts, or audit findings.

## Simulated distributed setting

The distributed setting is simulated on a single laptop. The project partitions records by region and trains local models separately, but it does not implement real network communication, privacy guarantees, secure aggregation, or production deployment.

## Model simplicity

The prototype uses logistic regression because it is fast, interpretable, and easy to reproduce. This makes the repository accessible, but it limits the complexity of the modeled procurement patterns.

## Risk label interpretation

The binary label means "synthetically generated audit risk." It should not be interpreted as fraud, corruption, supplier misconduct, or legal noncompliance.

## Practical use

The project is not suitable for operational decision-making. Real public-sector deployment would require domain validation, legal review, data governance, bias assessment, explainability, and human oversight.
