"""Synthetic data generator for distributed procurement risk auditing.

The generated data represent procurement records held by several regional
procurement nodes. The risk label is synthetic and should not be interpreted as
real fraud, corruption, or vendor misconduct.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_procurement_data(
    n_records: int = 5000,
    n_regions: int = 6,
    n_suppliers: int = 450,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic procurement transaction records.

    Args:
        n_records: Number of procurement records.
        n_regions: Number of distributed regional nodes.
        n_suppliers: Number of suppliers in the synthetic market.
        random_state: Reproducibility seed.

    Returns:
        DataFrame containing procurement features and a binary risk label.
    """
    rng = np.random.default_rng(random_state)

    regions = [f"region_{i+1}" for i in range(n_regions)]
    categories = ["IT", "construction", "medical", "office", "logistics"]
    procedures = ["open", "restricted", "emergency", "single_source"]

    region = rng.choice(regions, n_records, p=np.repeat(1 / n_regions, n_regions))
    supplier_id = rng.integers(1, n_suppliers + 1, n_records)
    category = rng.choice(categories, n_records, p=[0.22, 0.25, 0.18, 0.20, 0.15])
    procedure_type = rng.choice(procedures, n_records, p=[0.58, 0.20, 0.08, 0.14])

    region_effect = {r: rng.normal(0, 0.25) for r in regions}
    supplier_reliability = rng.beta(6, 2, n_suppliers + 1)
    supplier_history_risk = 1 - supplier_reliability[supplier_id]

    estimated_value = rng.lognormal(mean=10.4, sigma=0.75, size=n_records)
    value_z = (np.log1p(estimated_value) - np.log1p(estimated_value).mean()) / np.log1p(estimated_value).std()
    num_bidders = np.maximum(1, rng.poisson(lam=4.0 - 1.8 * (procedure_type == "single_source"), size=n_records))
    bid_spread = rng.gamma(shape=2.0, scale=0.08, size=n_records)
    award_delay_days = np.maximum(0, rng.normal(28, 12, n_records)).astype(int)
    contract_modifications = rng.poisson(lam=0.6 + 0.5 * (procedure_type == "emergency"), size=n_records)
    supplier_prior_awards = rng.poisson(lam=5 + 16 * supplier_reliability[supplier_id], size=n_records)

    emergency = (procedure_type == "emergency").astype(int)
    single_source = (procedure_type == "single_source").astype(int)
    low_competition = (num_bidders <= 2).astype(int)
    high_modifications = (contract_modifications >= 3).astype(int)

    logit = (
        -2.8
        + 0.85 * single_source
        + 0.72 * emergency
        + 0.65 * low_competition
        + 0.42 * high_modifications
        + 0.32 * value_z
        + 1.25 * supplier_history_risk
        + np.array([region_effect[r] for r in region])
        + rng.normal(0, 0.45, n_records)
    )
    probability = 1 / (1 + np.exp(-logit))
    risk_label = rng.binomial(1, probability)

    df = pd.DataFrame(
        {
            "record_id": np.arange(1, n_records + 1),
            "region": region,
            "supplier_id": supplier_id,
            "category": category,
            "procedure_type": procedure_type,
            "estimated_value": estimated_value.round(2),
            "num_bidders": num_bidders,
            "bid_spread": bid_spread.round(4),
            "award_delay_days": award_delay_days,
            "contract_modifications": contract_modifications,
            "supplier_prior_awards": supplier_prior_awards,
            "synthetic_risk_label": risk_label,
        }
    )
    return df


def save_synthetic_data(output_path: str | Path, **kwargs) -> Path:
    """Generate and save a synthetic dataset as CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_procurement_data(**kwargs)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    save_synthetic_data(Path("data") / "synthetic_procurement.csv")
