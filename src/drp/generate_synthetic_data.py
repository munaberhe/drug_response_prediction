from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_drug_response(
    n_samples: int = 500,
    n_genes: int = 100,
    n_signal_genes: int = 10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate a toy dataset for drug response prediction.

    - gene_expression: n_samples x n_genes matrix
    - drug_response: binary label (0 = resistant, 1 = sensitive)

    A small subset of genes (n_signal_genes) actually influence the label.
    """
    rng = np.random.default_rng(random_state)

    gene_ids = [f"GENE_{i:03d}" for i in range(n_genes)]

    # Base expression: normal noise
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_genes))

    # Choose signal genes
    signal_idx = np.arange(n_signal_genes)
    signal_weights = rng.normal(loc=1.5, scale=0.5, size=n_signal_genes)

    # Linear combination of signal genes + noise
    logit = X[:, signal_idx] @ signal_weights + rng.normal(0, 1.0, size=n_samples)

    # Probability via logistic function
    prob = 1 / (1 + np.exp(-logit))

    # Binary labels
    y = (prob > 0.5).astype(int)

    # Wrap into DataFrames
    expr_df = pd.DataFrame(X, columns=gene_ids)
    expr_df["sample_id"] = [f"SAMPLE_{i:03d}" for i in range(n_samples)]
    expr_df = expr_df.set_index("sample_id")

    resp_df = pd.DataFrame(
        {
            "sample_id": expr_df.index,
            "drug_name": "DRUG_X",
            "response_binary": y,  # 0 = resistant, 1 = sensitive
            "response_prob": prob,
        }
    )

    return expr_df, resp_df


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    expr_df, resp_df = generate_synthetic_drug_response()

    expr_path = out_dir / "gene_expression_synthetic.csv"
    resp_path = out_dir / "drug_response_synthetic.csv"

    expr_df.to_csv(expr_path)
    resp_df.to_csv(resp_path, index=False)

    print(f"Saved gene expression matrix to: {expr_path}")
    print(f"Saved drug response labels to: {resp_path}")


if __name__ == "__main__":
    main()

