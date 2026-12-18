## **Usage Example**

Here is the granular, step-by-step guide to executing the end-to-end primary pipeline for **"Selection-Aware Certification of Client-Constrained Fraud Rule Portfolios Under Synthetic Distribution Shift"**. This example demonstrates how to synthetically generate the three raw tables of the study (`bal_raw`, `chrono_raw` and `baf_raw`), load the study configuration from `config.yaml`, and execute the primary pipeline for one balanced and one chronological dataset with the `run_task_16` orchestrator, which runs each dataset end to end from validated input to the held-out outcome triple.

**Assumption.** All the callables of the study are defined in a single Jupyter notebook, `selection_aware_certification_of_client_constrained_fraud_rule_portfolios_draft.ipynb`, and there is no folder of `.py` modules. The code below is meant to be run in new cells at the end of that notebook, after its import cell, its Supporting Definitions cell and its Task 1 to Task 24 cells have been executed, so every callable it uses (`verify_config`, `run_config_gate_task_1`, `run_task_16`) is already in memory. `config.yaml` is assumed to be saved in the working directory.

**Scope.** The two synthetic generators below are re-specified from the paper and from the configuration's `balanced_generator` and `chronological_generator` sections; the paper's own generator code is not available, so results from these frames are illustrations of the pipeline, not the paper's numbers. The `baf_raw` table generated here only reproduces the schema of the public BAF Base release so that the data structure can be inspected; the real release must be ingested with its recorded checksum, and the BAF arm is run by `run_task_18`, not by `run_task_16`.

### **Step 1: Synthetic Data Generation (`bal_raw`, `chrono_raw`, `baf_raw`)**

The raw tables carry the exact column names and dtypes of `config["raw_input_schemas"]`. All three are generated with NumPy's `PCG64` generator, which serves here as the functionally similar alternative to Faker: every column is numeric or a categorical code, so there are no names, addresses or free-text fields for Faker to produce, and a seeded `PCG64` stream makes each table reproducible.

**Methodology:**
1. **Balanced generator (`bal_raw`):** one dataset has 3,000 training, 1,500 validation and 3,000 held-out rows, with the partition tag `part` frozen at generation time. A latent fraud state $y_{i}$ is drawn with prevalence $\pi$. The first three of the five score features are shifted by the score strength $\mu$ (weak 1.0, strong 2.0) for fraud, and the last two are pure noise (`noise_features_per_dataset` is 2). Under *complementary* topology each fraud record carries one latent subtype that only one reason code detects, with sensitivity $s$ (low 0.30, high 0.60); under *redundant* topology one latent reason state switches all eight reason codes together. Every reason code also fires at the nuisance rate $\nu=0.05$. Moderate held-out degradation halves the score shift and doubles the noise standard deviation on held-out rows only, so labels and the decision function are unchanged under the shift. Observed labels flip independently with probability $\eta$.
2. **Chronological generator (`chrono_raw`):** eight months of 1,000 records; months 0 to 4 are training, month 5 validation and months 6 and 7 held-out. The score shift is attenuated by the month's `shift_severity` (0 for months 0 to 5, 0.25 and 0.45 for months 6 and 7), and `part` is derived from `month` on every row.
3. **BAF schema (`baf_raw`):** a small table with the BAF Base columns, the `-1` missing-value sentinel in the five sentinel columns, months 0 to 7 and a low fraud prevalence.

```python
# Import the modules the usage example needs beyond the notebook's imports
import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import pandas as pd
import yaml

# Declare the eight reason-code and five score-feature column names
SCORE_COLUMNS = tuple(f"score_{k}" for k in range(1, 6))
REASON_COLUMNS = tuple(f"reason_{j}" for j in range(1, 9))


def _draw_reason_codes(
    rng: np.random.Generator,
    y_latent: np.ndarray,
    structure: str,
    sensitivity: float,
    nuisance_rate: float,
) -> Dict[str, np.ndarray]:
    """
    Draw the eight binary reason codes under one reason-code topology.

    Parameters
    ----------
    rng : np.random.Generator
        Seeded PCG64 generator for this dataset.
    y_latent : np.ndarray
        Latent fraud state, int8 in {0, 1}, one entry per record.
    structure : str
        Reason-code topology, ``"complementary"`` or ``"redundant"``.
    sensitivity : float
        Probability that a fraud record triggers its reason code(s).
    nuisance_rate : float
        Probability that any reason code fires on any record by chance.

    Returns
    -------
    Dict[str, np.ndarray]
        Mapping from ``reason_1`` ... ``reason_8`` to int8 arrays.

    Raises
    ------
    ValueError
        If ``structure`` is not one of the two declared topologies.
    """
    # Reject an undeclared topology instead of silently defaulting
    if structure not in ("complementary", "redundant"):
        raise ValueError(f"unknown structure {structure!r}")
    # Count the records in the dataset
    n = y_latent.size
    # Prepare the output mapping
    reasons: Dict[str, np.ndarray] = {}
    # Complementary: each fraud record has one subtype seen by one code
    if structure == "complementary":
        # Draw one latent subtype per record, 1..8
        subtype = rng.integers(1, len(REASON_COLUMNS) + 1, size=n)
        # Build each reason code from its own subtype
        for j, name in enumerate(REASON_COLUMNS, start=1):
            # Fraud of subtype j detected with probability s
            hit = ((y_latent == 1) & (subtype == j)
                   & (rng.random(n) < sensitivity))
            # Chance firing at the nuisance rate on every record
            noise = rng.random(n) < nuisance_rate
            # Store the union of detection and chance firing as int8
            reasons[name] = (hit | noise).astype(np.int8)
    # Redundant: one latent reason state switches every code together
    else:
        # Draw the shared reason state for fraud records
        state = (y_latent == 1) & (rng.random(n) < sensitivity)
        # Build each reason code from the shared state plus chance firing
        for name in REASON_COLUMNS:
            # Chance firing at the nuisance rate on every record
            noise = rng.random(n) < nuisance_rate
            # Store the union of the shared state and chance firing
            reasons[name] = (state | noise).astype(np.int8)
    # Return the eight reason codes
    return reasons


def generate_bal_raw(
    config: Mapping[str, Any],
    dataset_id: int,
    structure: str,
    prevalence_pi: float,
    label_flip_eta: float,
    score_strength_level: str,
    reason_sensitivity_level: str,
    holdout_degradation: str,
    replicate_index: int,
    seed: int,
) -> pd.DataFrame:
    """
    Generate one balanced-generator dataset with the ``bal_raw`` schema.

    Parameters
    ----------
    config : Mapping[str, Any]
        Study configuration; reads ``balanced_generator``.
    dataset_id : int
        Dataset identifier, 0..4799.
    structure : str
        ``"complementary"`` or ``"redundant"``.
    prevalence_pi : float
        Latent prevalence, 0.03 or 0.07.
    label_flip_eta : float
        Independent label-flip probability, 0.0 or 0.05.
    score_strength_level : str
        ``"weak"`` or ``"strong"``.
    reason_sensitivity_level : str
        ``"low"`` or ``"high"``.
    holdout_degradation : str
        ``"absent"`` or ``"moderate"``.
    replicate_index : int
        Replicate within the structure-condition cell, 0..74.
    seed : int
        Seed of the dataset's PCG64 stream.

    Returns
    -------
    pd.DataFrame
        7,500 rows (3,000 train, 1,500 val, 3,000 holdout) with the 25
        columns of ``config["raw_input_schemas"]["bal_raw"]``.

    Raises
    ------
    ValueError
        If a factor level is outside its declared domain.
    """
    # Read the balanced-generator section of the configuration
    bg = config["balanced_generator"]
    # Validate every factor against its declared domain
    if prevalence_pi not in bg["prevalence_pi_levels"]:
        raise ValueError(f"prevalence_pi {prevalence_pi} not declared")
    if label_flip_eta not in bg["label_flip_eta_levels"]:
        raise ValueError(f"label_flip_eta {label_flip_eta} not declared")
    if holdout_degradation not in bg["holdout_degradation_levels"]:
        raise ValueError(f"holdout_degradation {holdout_degradation!r}")
    # Look up the adopted level values (S3 reconstructions)
    mu = bg["score_strength_level_values"][score_strength_level]
    s = bg["reason_sensitivity_level_values"][reason_sensitivity_level]
    # Create the dataset's own seeded generator
    rng = np.random.Generator(np.random.PCG64(seed))
    # Read the three partition sizes
    n_tr, n_va = bg["train_size"], bg["validation_size"]
    n_ho = bg["holdout_size"]
    # Total rows per dataset: 3,000 + 1,500 + 3,000 = 7,500
    n = n_tr + n_va + n_ho
    # Freeze the partition tag at generation time
    part = np.array(["train"] * n_tr + ["val"] * n_va + ["holdout"] * n_ho)
    # Draw the latent fraud state with prevalence pi
    y_latent = (rng.random(n) < prevalence_pi).astype(np.int8)
    # Read the degradation magnitudes for held-out rows
    deg = bg["holdout_degradation_magnitude"][holdout_degradation]
    # Mark the held-out rows, the only rows that may be shifted
    is_holdout = part == "holdout"
    # Scale the score shift on held-out rows only
    mu_scale = np.where(is_holdout, deg["score_mu_scale"], 1.0)
    # Scale the score noise on held-out rows only
    noise_sd = np.where(is_holdout, deg["noise_sd"], 1.0)
    # Number of informative scores: five minus the two noise features
    n_informative = (bg["score_feature_count"]
                     - bg["noise_features_per_dataset"])
    # Assemble the identifier, factor and label columns in schema order
    frame = pd.DataFrame({
        "record_id": np.arange(n, dtype=np.int64),
        "dataset_id": np.full(n, dataset_id, dtype=np.int16),
        "structure": pd.Categorical(
            [structure] * n, categories=["complementary", "redundant"]),
        "prevalence_pi": np.full(n, prevalence_pi, dtype=np.float64),
        "label_flip_eta": np.full(n, label_flip_eta, dtype=np.float64),
        "score_strength_level": pd.Categorical(
            [score_strength_level] * n, categories=["weak", "strong"]),
        "reason_sensitivity_level": pd.Categorical(
            [reason_sensitivity_level] * n, categories=["low", "high"]),
        "holdout_degradation": pd.Categorical(
            [holdout_degradation] * n, categories=["absent", "moderate"]),
        "replicate_index": np.full(n, replicate_index, dtype=np.int16),
        "part": pd.Categorical(part, categories=["train", "val", "holdout"]),
        "y_latent": y_latent,
    })
    # Flip each observed label independently with probability eta
    flip = rng.random(n) < label_flip_eta
    # Store the observed label, the only label that enters any metric
    frame["y_observed"] = np.where(flip, 1 - y_latent, y_latent).astype(
        np.int8)
    # Draw the five score features
    for k, name in enumerate(SCORE_COLUMNS, start=1):
        # Informative scores: x = mu * scale * y_latent + sd * z
        shift = mu * mu_scale * y_latent if k <= n_informative else 0.0
        # Noise scores carry no signal: x = sd * z
        frame[name] = (shift + noise_sd * rng.standard_normal(n)).astype(
            np.float64)
    # Draw the eight reason codes under the declared topology
    reasons = _draw_reason_codes(
        rng, y_latent, structure, s, bg["nuisance_reason_rate_nu"])
    # Attach the reason codes in schema order
    for name in REASON_COLUMNS:
        frame[name] = reasons[name]
    # Return the dataset
    return frame


def generate_chrono_raw(
    config: Mapping[str, Any],
    dataset_id: int,
    structure: str,
    prevalence_pi: float,
    label_flip_eta: float,
    score_strength_level: str,
    reason_sensitivity_level: str,
    replicate_index: int,
    seed: int,
) -> pd.DataFrame:
    """
    Generate one chronological dataset with the ``chrono_raw`` schema.

    Parameters
    ----------
    config : Mapping[str, Any]
        Study configuration; reads ``balanced_generator`` for the level
        values and ``chronological_generator`` for months and shift.
    dataset_id : int
        Numeric dataset identifier, stored in an object column as the
        schema declares; it must not collide with a balanced identifier.
    structure, prevalence_pi, label_flip_eta : str, float, float
        Factor levels, as in ``generate_bal_raw``.
    score_strength_level, reason_sensitivity_level : str, str
        Factor levels, as in ``generate_bal_raw``.
    replicate_index : int
        Replicate within the cell, 0..24.
    seed : int
        Seed of the dataset's PCG64 stream.

    Returns
    -------
    pd.DataFrame
        8,000 rows, 1,000 per month 0..7, with the 26 columns of
        ``config["raw_input_schemas"]["chrono_raw"]``.

    Raises
    ------
    ValueError
        If a factor level is outside its declared domain.
    """
    # Read the two generator sections of the configuration
    bg = config["balanced_generator"]
    cg = config["chronological_generator"]
    # Validate the factors shared with the balanced generator
    if prevalence_pi not in bg["prevalence_pi_levels"]:
        raise ValueError(f"prevalence_pi {prevalence_pi} not declared")
    if label_flip_eta not in bg["label_flip_eta_levels"]:
        raise ValueError(f"label_flip_eta {label_flip_eta} not declared")
    # Look up the adopted level values
    mu = bg["score_strength_level_values"][score_strength_level]
    s = bg["reason_sensitivity_level_values"][reason_sensitivity_level]
    # Create the dataset's own seeded generator
    rng = np.random.Generator(np.random.PCG64(seed))
    # Lay out months 0..7 with 1,000 records each
    month = np.repeat(np.arange(8, dtype=np.int16), cg["rows_per_month"])
    # Count the records: 8 x 1,000 = 8,000
    n = month.size
    # Read the month-indexed shift severities (YAML keys are strings)
    severity_by_month = {
        int(m): float(v) for m, v in cg["shift_severity_by_month"].items()}
    # Attach each record's shift severity
    severity = np.array([severity_by_month[int(m)] for m in month])
    # Derive part from month: train 0..4, val 5, holdout 6..7
    part = np.where(
        np.isin(month, cg["train_months"]), "train",
        np.where(month == cg["validation_month"], "val", "holdout"))
    # Draw the latent fraud state with prevalence pi
    y_latent = (rng.random(n) < prevalence_pi).astype(np.int8)
    # Number of informative scores
    n_informative = (bg["score_feature_count"]
                     - bg["noise_features_per_dataset"])
    # Assemble the identifier, month and factor columns in schema order
    frame = pd.DataFrame({
        "record_id": np.arange(n, dtype=np.int64),
        "dataset_id": np.array([dataset_id] * n, dtype=object),
        "month": month,
        "part": pd.Categorical(part, categories=["train", "val", "holdout"]),
        "structure": pd.Categorical(
            [structure] * n, categories=["complementary", "redundant"]),
        "prevalence_pi": np.full(n, prevalence_pi, dtype=np.float64),
        "label_flip_eta": np.full(n, label_flip_eta, dtype=np.float64),
        "score_strength_level": pd.Categorical(
            [score_strength_level] * n, categories=["weak", "strong"]),
        "reason_sensitivity_level": pd.Categorical(
            [reason_sensitivity_level] * n, categories=["low", "high"]),
        "replicate_index": np.full(n, replicate_index, dtype=np.int16),
        "shift_severity": severity.astype(np.float64),
        "y_latent": y_latent,
    })
    # Flip each observed label independently with probability eta
    flip = rng.random(n) < label_flip_eta
    # Store the observed label
    frame["y_observed"] = np.where(flip, 1 - y_latent, y_latent).astype(
        np.int8)
    # Draw the scores, attenuating the signal by the month's severity
    for k, name in enumerate(SCORE_COLUMNS, start=1):
        # Informative scores: x = mu * (1 - severity) * y_latent + z
        shift = mu * (1.0 - severity) * y_latent if k <= n_informative else 0.0
        # Store the float64 score
        frame[name] = (shift + rng.standard_normal(n)).astype(np.float64)
    # Draw the eight reason codes under the declared topology
    reasons = _draw_reason_codes(
        rng, y_latent, structure, s, bg["nuisance_reason_rate_nu"])
    # Attach the reason codes in schema order
    for name in REASON_COLUMNS:
        frame[name] = reasons[name]
    # Return the dataset
    return frame


def generate_baf_raw(
    config: Mapping[str, Any],
    rows_per_month: int = 2_000,
    fraud_rate: float = 0.011,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    Generate a schema-faithful synthetic stand-in for BAF Base.

    The real BAF Base release (Kaggle Version 2) must be ingested with
    its recorded checksum; this table only reproduces its columns,
    dtypes, months, ``-1`` sentinels and low prevalence so that the
    data structure can be inspected.

    Parameters
    ----------
    config : Mapping[str, Any]
        Study configuration; reads ``raw_input_schemas["baf_raw"]``.
    rows_per_month : int, optional
        Records per month 0..7. Default is 2,000.
    fraud_rate : float, optional
        Fraud prevalence of ``fraud_bool``. Default is 0.011.
    seed : int, optional
        Seed of the PCG64 stream. Default is 2026.

    Returns
    -------
    pd.DataFrame
        ``8 * rows_per_month`` rows with the label, ``month``, the
        admitted numeric, binary and categorical features and the
        excluded ``device_fraud_count``.

    Raises
    ------
    ValueError
        If ``rows_per_month`` is not positive or ``fraud_rate`` is not
        in (0, 1).
    """
    # Validate the size and prevalence arguments
    if rows_per_month <= 0:
        raise ValueError("rows_per_month must be positive")
    if not 0.0 < fraud_rate < 1.0:
        raise ValueError("fraud_rate must lie in (0, 1)")
    # Read the declared BAF schema and its sentinel value
    schema = config["raw_input_schemas"]["baf_raw"]
    sentinel = schema["missing_value_sentinel"]
    # Create the seeded generator
    rng = np.random.Generator(np.random.PCG64(seed))
    # Lay out months 0..7
    month = np.repeat(np.arange(8, dtype=np.int16), rows_per_month)
    # Count the records
    n = month.size
    # Draw the fraud label at the declared low prevalence
    fraud = (rng.random(n) < fraud_rate).astype(np.int8)

    def with_sentinel(values: np.ndarray, p_missing: float) -> np.ndarray:
        """Replace a fraction ``p_missing`` of values by the -1 sentinel."""
        # Mark the missing entries
        missing = rng.random(n) < p_missing
        # Write the literal sentinel, never an imputed value
        return np.where(missing, sentinel, values)

    # Assemble the label, month and numeric features
    frame = pd.DataFrame({
        "fraud_bool": fraud,
        "month": month,
        "income": rng.choice(np.round(np.arange(0.1, 1.0, 0.1), 1), n),
        "name_email_similarity": np.clip(
            rng.beta(2.0, 2.0, n) - 0.15 * fraud, 0.0, 1.0),
        "prev_address_months_count": with_sentinel(
            rng.integers(5, 380, n), 0.70).astype(np.int32),
        "current_address_months_count": with_sentinel(
            rng.integers(0, 400, n), 0.01).astype(np.int32),
        "customer_age": (10 * rng.integers(2, 9, n)).astype(np.int16),
        "days_since_request": rng.exponential(1.0, n),
        "intended_balcon_amount": with_sentinel(
            rng.uniform(0.0, 110.0, n), 0.74),
        "zip_count_4w": rng.integers(1, 6_800, n).astype(np.int32),
        "velocity_6h": rng.gamma(2.0, 2_800.0, n),
        "velocity_24h": rng.gamma(4.0, 1_200.0, n),
        "velocity_4w": rng.normal(4_850.0, 900.0, n),
        "bank_branch_count_8w": rng.integers(0, 2_400, n).astype(np.int32),
        "date_of_birth_distinct_emails_4w": rng.poisson(9.5, n).astype(
            np.int32),
        "credit_risk_score": (rng.normal(130.0, 70.0, n)
                              + 40.0 * fraud).astype(np.int32),
        "bank_months_count": with_sentinel(
            rng.integers(1, 33, n), 0.25).astype(np.int32),
        "proposed_credit_limit": rng.choice(
            [200.0, 500.0, 1_000.0, 1_500.0, 2_000.0], n),
        "session_length_in_minutes": rng.gamma(1.5, 5.5, n),
        "device_distinct_emails_8w": with_sentinel(
            rng.choice([0, 1, 2], n, p=[0.03, 0.94, 0.03]), 0.001).astype(
                np.int16),
    })
    # Add the six admitted binary features as int8
    for name, p in (("email_is_free", 0.53), ("phone_home_valid", 0.42),
                    ("phone_mobile_valid", 0.89), ("has_other_cards", 0.22),
                    ("foreign_request", 0.03),
                    ("keep_alive_session", 0.58)):
        # Draw the binary indicator
        frame[name] = (rng.random(n) < p).astype(np.int8)
    # Add the five admitted categorical features with BAF-style levels
    levels = {
        "payment_type": ["AA", "AB", "AC", "AD", "AE"],
        "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
        "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
        "source": ["INTERNET", "TELEAPP"],
        "device_os": ["linux", "macintosh", "other", "windows", "x11"],
    }
    # Draw each categorical column over its explicit level set
    for name, cats in levels.items():
        # Store the column as a pandas categorical
        frame[name] = pd.Categorical(rng.choice(cats, n), categories=cats)
    # Add the excluded device_fraud_count (kept only for the schema audit)
    frame["device_fraud_count"] = np.zeros(n, dtype=np.int32)
    # Return the table
    return frame
```

With the generators defined, draw one balanced dataset, one chronological dataset and the BAF-schema table. The balanced dataset is a strong-signal, high-sensitivity cell with moderate held-out degradation, so the held-out scores are shifted; the chronological dataset is a weak, low-sensitivity cell with label noise.

```python
# Read the configuration once for the generators (Step 2 reads it again)
with open("config.yaml", "r", encoding="utf-8") as handle:
    generator_config = yaml.safe_load(handle)["STUDY_CONFIG"]

# Draw one balanced dataset: complementary, pi 0.07, eta 0, strong/high
bal_raw = generate_bal_raw(
    generator_config, dataset_id=0, structure="complementary",
    prevalence_pi=0.07, label_flip_eta=0.0, score_strength_level="strong",
    reason_sensitivity_level="high", holdout_degradation="moderate",
    replicate_index=0, seed=20261103)

# Draw one chronological dataset; its id 4800 cannot collide with 0..4799
chrono_raw = generate_chrono_raw(
    generator_config, dataset_id=4800, structure="redundant",
    prevalence_pi=0.03, label_flip_eta=0.05, score_strength_level="weak",
    reason_sensitivity_level="low", replicate_index=0, seed=7)

# Draw the BAF-schema stand-in (consumed by run_task_18, not run_task_16)
baf_raw = generate_baf_raw(generator_config)

# Verify every synthetic table carries exactly the declared columns
for name, frame in (("bal_raw", bal_raw), ("chrono_raw", chrono_raw)):
    declared = list(generator_config["raw_input_schemas"][name]["columns"])
    assert list(frame.columns) == declared, name

# Preview the shapes, partitions and observed prevalence
print(bal_raw.shape, bal_raw["part"].value_counts().to_dict())
print(chrono_raw.shape, chrono_raw.groupby("month").size().to_dict())
print(baf_raw.shape, round(float(baf_raw["fraud_bool"].mean()), 4))
print(bal_raw.dtypes.value_counts().to_dict())
```

### **Step 2: Loading the Configuration (`config.yaml`)**

The study relies on one frozen configuration, `STUDY_CONFIG`, saved as `config.yaml` in the working directory. YAML stores the notebook's tuples as lists, its sets as sorted lists and the integer month keys of `shift_severity_by_month` as strings; the pipeline accepts this form unchanged, which the notebook's own `verify_config` confirms before anything runs.

**Methodology:**
1. **File I/O:** open `config.yaml` as UTF-8 text.
2. **Parsing:** `yaml.safe_load` returns a nested dictionary whose single top-level key is `STUDY_CONFIG`; its value is the configuration.
3. **Verification:** `verify_config` executes the configuration's blocking assertions (the family size $M=\sum_{k=1}^{4}\binom{10}{k}=385$, the levels $\alpha^{\ast}=0.05/385$ and $0.05/30$, the count-to-rate identities and the row reconciliations), and `run_config_gate_task_1` runs Task 1's configuration gate, whose output is the dependency that `run_task_16` requires.

```python
def load_study_configuration(path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load ``STUDY_CONFIG`` from a YAML file and verify it.

    Parameters
    ----------
    path : str, optional
        Path to the YAML file. Default is ``"config.yaml"``.

    Returns
    -------
    Dict[str, Any]
        The verified study configuration.

    Raises
    ------
    TypeError
        If ``path`` is not a string or the file does not hold a
        ``STUDY_CONFIG`` mapping.
    FileNotFoundError
        If the file does not exist.
    AssertionError
        If a blocking assertion of ``verify_config`` fails.
    """
    # Validate the argument type
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    # Fail loudly when the file is missing; never fall back to defaults
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found in {Path.cwd()}")
    # Parse the YAML document safely
    with open(path, "r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    # Require the single top-level key that names the dictionary
    if not isinstance(document, dict) or "STUDY_CONFIG" not in document:
        raise TypeError("config.yaml must hold a STUDY_CONFIG mapping")
    # Extract the configuration
    loaded = document["STUDY_CONFIG"]
    # Execute the notebook's blocking configuration assertions
    assert verify_config(loaded) is True
    # Return the verified configuration
    return loaded


# Load and verify the configuration
config = load_study_configuration("config.yaml")

# Run Task 1's configuration gate; run_task_16 requires its output
task_1_output = run_config_gate_task_1(
    config=config, output_dir=Path("study_outputs") / "task_1")

# Require the gate to pass before any dataset is processed
assert task_1_output["gate_passed"] is True
print(sorted(config)[:6], "...", len(config), "sections")
```

### **Step 3: Preparing the Inputs of `run_task_16`**

`run_task_16` never receives held-out rows in memory. Each dataset is handed over as its training and validation rows only, and its held-out rows are written to a Parquet file whose SHA-256 is sealed before the run; Task 13 recomputes that checksum before it reads the file, which enforces the holdout wall. The other inputs fix the grid:

- `dataset_ids`: the datasets to run, here 0 (balanced) and 4800 (chronological).
- `pools`: `"shallow"` (the readable pool) and `"cart"` (CART positive-leaf paths).
- `objectives`: `"precision_floor"` (maximize recall subject to precision of at least $\tau_{P}$) and `"recall_floor"` (maximize precision subject to recall of at least $\tau_{R}$).
- `floors_by_objective`: the paper's design floors, $\tau_{P}\in\lbrace 0.60, 0.75\rbrace$ and $\tau_{R}\in\lbrace 0.30, 0.50\rbrace$.
- `cache_root`: where per-stage artifacts and certificates are cached and verified on resume.

```python
def seal_holdout(
    frame: pd.DataFrame, path: Path
) -> tuple[pd.DataFrame, Path, str]:
    """
    Split off the held-out rows, write them to Parquet and hash them.

    Parameters
    ----------
    frame : pd.DataFrame
        One raw dataset carrying the ``part`` column.
    path : Path
        Destination Parquet file for the held-out rows.

    Returns
    -------
    tuple[pd.DataFrame, Path, str]
        The training-and-validation frame, the held-out file path and
        the SHA-256 hex digest of the file's exact bytes.

    Raises
    ------
    ValueError
        If the frame has no held-out rows.
    """
    # Mark the held-out rows by their generation-time tag
    is_holdout = frame["part"].astype(str).to_numpy() == "holdout"
    # Refuse a dataset without a holdout partition
    if not is_holdout.any():
        raise ValueError("dataset has no holdout rows")
    # Keep the training and validation rows for the pipeline
    development = frame.loc[~is_holdout].reset_index(drop=True)
    # Isolate the held-out rows
    holdout = frame.loc[is_holdout].reset_index(drop=True)
    # Create the destination folder
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write the held-out rows once
    holdout.to_parquet(path, index=False)
    # Seal the exact file bytes with SHA-256
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    # Return the three inputs run_task_16 needs per dataset
    return development, path, checksum


# Seal the holdout of each dataset
data_dir = Path("study_outputs") / "holdouts"
bal_dev, bal_path, bal_sha = seal_holdout(bal_raw, data_dir / "ds_0.parquet")
chr_dev, chr_path, chr_sha = seal_holdout(
    chrono_raw, data_dir / "ds_4800.parquet")

# Assemble the keyword inputs of run_task_16
pipeline_inputs = {
    "config": config,
    "dependency_output": task_1_output,
    "dataset_frames": {0: bal_dev, 4800: chr_dev},
    "holdout_paths": {0: bal_path, 4800: chr_path},
    "holdout_checksums": {0: bal_sha, 4800: chr_sha},
    "dataset_ids": (0, 4800),
    "pools": ("shallow", "cart"),
    "objectives": ("precision_floor", "recall_floor"),
    "floors_by_objective": {
        "precision_floor": (0.60, 0.75),
        "recall_floor": (0.30, 0.50),
    },
    "cache_root": Path("study_outputs") / "cache",
}
```

### **Step 4: Executing the Pipeline (`run_task_16`)**

For each dataset, pool, objective and floor, `run_task_16` runs the Task 1 to 13 primitives in dependency order: cleansing and leakage-free features, per-site seeds, the deterministic 80/20 candidate-fit/rank split and the validation halves, the readable and CART pools, the training-only top-10 shortlist, the $385$-portfolio family, union metrics on $C(S)=\bigcup_{r_{j}\in S}C_{j}$, the exact one-sided Clopper–Pearson bounds at $\alpha^{\ast}=0.05/385$, the five selection policies and the single held-out evaluation. Each dataset yields $2\times 4\times 5=40$ method rows.

```python
# =============================================================================
# Execution of the primary pipeline for two datasets
# =============================================================================

# Run the orchestrator over the full pool, objective and floor grid
results = run_task_16(**pipeline_inputs)

# Two datasets x 2 pools x 4 floors x 5 policies = 80 method rows
assert results["total_rows"] == 80

# The holdout wall: each file was unchanged when evaluated
for dataset_id, wall in results["wall_checks"].items():
    print(dataset_id, "holdout unchanged:", wall["unchanged"])

# Inspect the method rows: key columns and the outcome triple D, V, A
method_rows = results["method_rows"]
print(method_rows.columns.tolist())
print(method_rows.head(10).to_string(index=False))
```

Each row carries the canonical key (`arm`, `generator_id`, `dataset_id`, `pool`, `objective`, `floor_level`, `policy`) and the three-outcome triple: deployment `D`, violation `V` and attainment `A`. A policy that abstains has `D = 0`, its violation is undefined (missing, shown as `NaN` in pandas, never 0) and its attainment is 0. The summary below computes the three outcomes per arm and policy, with the conditional violation rate taken over deployed rows only.

```python
# Deployment rate, conditional violation rate and all-case attainment
summary = method_rows.groupby(["arm", "policy"]).agg(
    deployment=("D", "mean"),
    violation_given_deployed=("V", "mean"),
    attainment=("A", "mean"),
    rows=("D", "size"),
)
# Print the triple; pandas' mean skips the undefined violations
print(summary.round(3).to_string())

# Count the abstentions, which are an authorized outcome, not a failure
abstained = method_rows.loc[method_rows["D"] == 0]
print("abstentions:", len(abstained),
      "violations recorded for them:", int(abstained["V"].notna().sum()))
```

The outputs of this example describe two synthetic datasets only. The paper's figures come from the full factorial of 6,400 datasets and 256,000 method rows, which `run_task_17` executes with `run_task_16` and aggregates with Tasks 14 and 15.

### **Summary of the Execution Flow**

1. **Data generation:** `bal_raw` (7,500 rows, 3,000/1,500/3,000 tagged at generation) and `chrono_raw` (8,000 rows, months 0 to 7) are drawn from re-specified generators with the configured factor levels; `baf_raw` reproduces the BAF Base schema for inspection.
2. **Configuration:** `config.yaml` is loaded into `config`, verified by `verify_config`, and passed through Task 1's configuration gate.
3. **Holdout sealing:** each dataset's held-out rows are written to Parquet and sealed by SHA-256; only training and validation rows enter the pipeline in memory.
4. **Candidate generation and freeze:** for each pool, candidates are fit on the 80% candidate-fit partition, ranked on the 20% rank partition, and the top 10 are frozen before any validation row is read.
5. **Union metrics and certification:** all $385$ portfolios of one to four rules are scored on the unique union of matched records, and exact one-sided Clopper–Pearson bounds at $\alpha^{\ast}=0.05/385$ decide certification against each floor.
6. **Selection:** the five policies (training point, five-point margin, full-validation point, half-validation certification, full-validation certification) each select a portfolio or abstain.
7. **Held-out evaluation:** the sealed holdout is opened once, its checksum re-verified, and each deployed portfolio yields deployment, violation and attainment; 40 rows per dataset are returned with their certificates, cache inventory and wall checks.
