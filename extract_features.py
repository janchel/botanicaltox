"""
extract_features.py
-------------------
Convert SMILES strings into numerical molecular descriptors using RDKit.

This module is derived from the FINAL_MCS_TRAINING_2026.ipynb notebook.
It reads compounds from an Excel/CSV file, generates the 217 RDKit 2026.03
descriptors plus four topological indices (Wiener, Zagreb1, Zagreb2,
Balaban_RDKit) — 221 features total — and writes the feature matrix to a
CSV file. `compute_features_in_batches()` provides a lower-memory variant
used by the web training pipeline.

Usage:
    python extract_features.py --input datasets/compounds.xlsx --output datasets/features.csv
"""

import argparse
import os
import signal
import sys
import threading
import warnings
from pathlib import Path

# Cap BLAS/OpenMP threads before numpy/rdkit import (see app.py for why).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Descriptors import MoleculeDescriptors

warnings.filterwarnings("ignore")


class _SIGFPEError(Exception):
    """Raised when a SIGFPE signal is caught (floating-point exception)."""
    pass


def _sigfpe_handler(signum, frame):
    raise _SIGFPEError("SIGFPE: floating-point exception")


def _can_use_signal() -> bool:
    """signal.signal() only works in the main thread; in background worker
    threads it raises ValueError. SIGFPE protection is skipped there."""
    return isinstance(threading.current_thread(), threading._MainThread)


def _sigfpe_protected(fn, mol):
    """Call an RDKit descriptor function with SIGFPE protection.

    Descriptors that call CharacteristicPolynomial (BalabanJ, Ipc, AvgIpc)
    can trigger SIGFPE via numpy.dot — a C-level signal that Python's
    except won't catch.  We install a temporary handler and return NaN
    on failure so the molecule isn't lost entirely.

    In a non-main thread (e.g. a background training job) signal handlers
    cannot be installed, so we fall back to a plain try/except.
    """
    if not _can_use_signal():
        try:
            return fn(mol)
        except Exception:
            return np.nan
    old_handler = signal.signal(signal.SIGFPE, _sigfpe_handler)
    try:
        return fn(mol)
    except (_SIGFPEError, Exception):
        return np.nan
    finally:
        signal.signal(signal.SIGFPE, old_handler)


# Descriptors known to call CharacteristicPolynomial — need SIGFPE guard
_SIGFPE_RISK_DESCRIPTORS = {"BalabanJ", "Ipc", "AvgIpc"}


def _safe_balaban_j(mol):
    """Compute BalabanJ with SIGFPE protection."""
    return _sigfpe_protected(Descriptors.BalabanJ, mol)


def parse_smiles_column(df: pd.DataFrame) -> str:
    """Auto-detect the SMILES column (case-insensitive)."""
    for col in df.columns:
        if col.strip().lower() in ("smiles", "smile", "canonical_smiles"):
            return col
    # Fallback: take the first column that looks like SMILES
    for col in df.columns:
        sample = str(df[col].dropna().iloc[0]) if len(df) > 0 else ""
        if any(c in sample for c in ("C", "N", "O", "=", "(", ")")):
            return col
    raise ValueError(
        "Could not auto-detect a SMILES column. "
        "Ensure the file has a column named 'Smiles' or 'SMILES'."
    )


def load_compounds(path: str) -> pd.DataFrame:
    """Load compounds from an Excel or CSV file."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}. Use .xlsx or .csv")


def create_molecules(smiles_series: pd.Series) -> list:
    """Convert SMILES strings to RDKit Mol objects (with explicit hydrogens)."""
    mol_list = []
    failed = 0
    for i, smi in enumerate(smiles_series):
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                print(f"  [WARNING] Could not parse SMILES at row {i}: {smi}")
                failed += 1
                mol_list.append(None)
            else:
                mol = Chem.AddHs(mol)
                mol_list.append(mol)
        except Exception as e:
            print(f"  [WARNING] Error at row {i} ({smi}): {e}")
            failed += 1
            mol_list.append(None)
    if failed:
        print(f"  {failed} SMILES failed to parse (will be dropped).")
    return mol_list


def compute_all_rdkit_descriptors(mol_list: list) -> pd.DataFrame:
    """Compute all ~210 RDKit molecular descriptors, fault-tolerantly.

    Some RDKit descriptors (e.g. MaxEStateIndex / EStateIndices) can raise
    for particular molecules (overflow). One bad molecule used to crash the
    whole batch (and the request). Now each molecule is guarded:
      - fast path: compute all descriptors at once;
      - on failure: recompute descriptor-by-descriptor, skipping any that
        raise and leaving a NaN for that cell (later imputed/cleaned).
    """
    _EXCLUDE_DESCRIPTORS = set()  # all descriptors included; SIGFPE-risk ones handled in _safe_row
    descriptor_names = [
        x[0] for x in Descriptors._descList if x[0] not in _EXCLUDE_DESCRIPTORS
    ]
    descriptor_fns = dict(Descriptors._descList)
    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)

    def _safe_row(mol):
        # Wrap batch computation with SIGFPE guard — BalabanJ in the
        # calculator can trigger a C-level floating-point exception that
        # Python's except won't catch.  Only install the handler in the
        # main thread (signal.signal raises in background threads).
        if _can_use_signal():
            old_handler = signal.signal(signal.SIGFPE, _sigfpe_handler)
            try:
                row = list(calculator.CalcDescriptors(mol))
                signal.signal(signal.SIGFPE, old_handler)
                return row
            except (_SIGFPEError, Exception):
                signal.signal(signal.SIGFPE, old_handler)
                pass
        else:
            try:
                return list(calculator.CalcDescriptors(mol))
            except Exception:
                pass
        # Fallback: one descriptor at a time so a single failure can't
        # wipe out the whole molecule's features.
        row = []
        for name in descriptor_names:
            try:
                if name in _SIGFPE_RISK_DESCRIPTORS:
                    row.append(_sigfpe_protected(descriptor_fns[name], mol))
                else:
                    row.append(descriptor_fns[name](mol))
            except Exception:
                row.append(np.nan)
        return row

    values = []
    for mol in mol_list:
        if mol is None:
            values.append([np.nan] * len(descriptor_names))
        else:
            values.append(_safe_row(mol))

    result = pd.DataFrame(values, columns=descriptor_names)
    # Clean inf/NaN values that break scikit-learn
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0)
    return result.clip(lower=-1e10, upper=1e10)


def _largest_fragment(mol):
    """Return the largest connected fragment of a molecule.

    For salts or multi-component SMILES (e.g. 'CC(=O)O.[Na]'), topological
    indices are undefined across disconnected fragments.  We use the largest
    fragment (by atom count) — consistent with the notebook's approach.
    """
    mol_noh = Chem.RemoveHs(mol)
    frags = Chem.GetMolFrags(mol_noh, asMols=True, sanitizeFrags=False)
    if not frags:
        return mol_noh
    return max(frags, key=lambda m: m.GetNumAtoms())


def wiener_index(mol) -> float:
    """
    Wiener index: sum of shortest-path (topological) distances between every
    pair of heavy atoms in the molecular graph.
    Computed on the largest connected fragment (handles salts properly).
    """
    frag = _largest_fragment(mol)
    dist_matrix = Chem.GetDistanceMatrix(frag)
    return float(np.sum(dist_matrix) / 2)


def zagreb_indices(mol) -> tuple:
    """
    First (M1) and Second (M2) Zagreb indices, computed on the heavy-atom graph.
    Computed on the largest connected fragment (handles salts properly).

    M1 = sum of squared vertex degrees.
    M2 = sum, over all bonds, of the product of the degrees of its two endpoint atoms.
    """
    frag = _largest_fragment(mol)
    degrees = [atom.GetDegree() for atom in frag.GetAtoms()]
    m1 = sum(d ** 2 for d in degrees)
    m2 = sum(
        bond.GetBeginAtom().GetDegree() * bond.GetEndAtom().GetDegree()
        for bond in frag.GetBonds()
    )
    return m1, m2


def balaban_index(mol) -> float:
    """Balaban J index, computed on the largest connected fragment.

    Uses the same largest-fragment handling as Wiener/Zagreb (so salts and
    multi-component SMILES behave consistently) and is SIGFPE-safe.
    """
    frag = _largest_fragment(mol)
    return _safe_balaban_j(frag)


def compute_topological_indices(mol_list: list) -> pd.DataFrame:
    """Compute Wiener, Zagreb M1/M2, and Balaban J indices.

    Column names (Wiener, Zagreb1, Zagreb2, Balaban_RDKit) match the notebook
    shortlist output and the app's ranking route, so models trained here align
    exactly with the features computed at prediction/ranking time.
    """
    wiener_vals, m1_vals, m2_vals, balaban_vals = [], [], [], []
    for mol in mol_list:
        if mol is None:
            wiener_vals.append(np.nan)
            m1_vals.append(np.nan)
            m2_vals.append(np.nan)
            balaban_vals.append(np.nan)
        else:
            wiener_vals.append(wiener_index(mol))
            m1, m2 = zagreb_indices(mol)
            m1_vals.append(m1)
            m2_vals.append(m2)
            balaban_vals.append(balaban_index(mol))

    result = pd.DataFrame({
        "Wiener": wiener_vals,
        "Zagreb1": m1_vals,
        "Zagreb2": m2_vals,
        "Balaban_RDKit": balaban_vals,
    })
    # Clean inf/NaN values
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0)
    return result.clip(lower=-1e10, upper=1e10)


def compute_features_in_batches(smiles_values, batch_size: int | None = None,
                                progress=None):
    """Compute descriptors + topological indices batch by batch.

    Memory-friendly alternative to create_molecules() followed by
    compute_all_rdkit_descriptors(): molecules are parsed, described and
    discarded one batch at a time, so peak memory stays roughly constant
    instead of growing with the number of rows. This matters on small
    servers (the training pipeline runs inside a gunicorn worker with a
    shared RAM budget).

    Parameters
    ----------
    smiles_values : sequence of SMILES strings
    batch_size : int, optional
        Molecules per batch. Defaults to the CRABLOX_DESC_BATCH_SIZE env var
        or 1000.
    progress : callable, optional
        Called as ``progress(done, total, failed)`` after each batch so the
        caller can report progress during long extractions.

    Returns
    -------
    (features, failed_count)
        ``features`` is a DataFrame indexed 0..N-1 with the descriptor +
        topological columns. Rows whose SMILES could not be parsed are
        all-NaN so the caller can drop them with ``isna().all(axis=1)``.
    """
    if batch_size is None:
        batch_size = int(os.environ.get("CRABLOX_DESC_BATCH_SIZE", "1000"))
    batch_size = max(1, int(batch_size))

    values = list(smiles_values)
    total = len(values)
    parts = []
    failed = 0

    for start in range(0, total, batch_size):
        batch = values[start:start + batch_size]
        mols = []
        positions = []
        for j, smi in enumerate(batch):
            try:
                mol = Chem.MolFromSmiles(str(smi))
            except Exception:
                mol = None
            if mol is None:
                failed += 1
                continue
            try:
                mol = Chem.AddHs(mol)
            except Exception:
                failed += 1
                continue
            mols.append(mol)
            positions.append(start + j)

        if mols:
            desc = compute_all_rdkit_descriptors(mols)
            topo = compute_topological_indices(mols)
            feat = pd.concat([desc, topo], axis=1)
            feat.index = positions
            parts.append(feat)
        # mols go out of scope here — only this batch is ever held in memory.
        if progress is not None:
            progress(min(start + len(batch), total), total, failed)

    if not parts:
        return pd.DataFrame(), failed
    out = pd.concat(parts)
    return out.reindex(range(total)), failed


def main():
    parser = argparse.ArgumentParser(
        description="Extract molecular descriptors from SMILES compounds."
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to input Excel (.xlsx) or CSV (.csv) file containing SMILES."
    )
    parser.add_argument(
        "--output", "-o", default="datasets/features.csv",
        help="Path to output CSV file for the feature matrix (default: datasets/features.csv)."
    )
    parser.add_argument(
        "--smiles-col", default=None,
        help="Name of the SMILES column (auto-detected if not provided)."
    )
    args = parser.parse_args()

    print(f"[1/4] Loading compounds from: {args.input}")
    df = load_compounds(args.input)
    print(f"  Loaded {len(df)} rows.")

    smiles_col = args.smiles_col or parse_smiles_column(df)
    print(f"  Using SMILES column: '{smiles_col}'")

    print("[2/4] Creating molecular objects...")
    mol_list = create_molecules(df[smiles_col])

    # Drop rows where mol parsing failed
    valid_mask = [m is not None for m in mol_list]
    if not all(valid_mask):
        df = df[valid_mask].reset_index(drop=True)
        mol_list = [m for m in mol_list if m is not None]

    print(f"  {len(mol_list)} molecules successfully parsed.")

    print("[3/4] Computing RDKit descriptors (~210 descriptors)...")
    desc_df = compute_all_rdkit_descriptors(mol_list)
    print(f"  Computed {desc_df.shape[1]} descriptors.")

    print("[4/4] Computing topological indices (Wiener, Zagreb M1, M2)...")
    topo_df = compute_topological_indices(mol_list)
    print(f"  Computed {topo_df.shape[1]} topological indices.")

    # Combine everything
    original_cols = [c for c in df.columns if c != "mol"]
    result = pd.concat(
        [df[original_cols].reset_index(drop=True), desc_df, topo_df], axis=1
    )

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix.lower() == ".xlsx":
        result.to_excel(output_path, index=False)
    else:
        result.to_csv(output_path, index=False)

    print(f"\nDone! Feature matrix saved to: {output_path}")
    print(f"  Shape: {result.shape[0]} rows × {result.shape[1]} columns")
    return result


# ── Notebook-inspired improvements (refinedd_code.ipynb) ────────────────────

def scaffold_id(smiles):
    """Generic Bemis–Murcko scaffold (students' ver3+ methodology).

    Strips side chains to the ring-and-linker core, then replaces every atom
    with carbon and every bond with a single bond, so all analogues of one
    series share one group and stay on one side of the train/test split.
    The older InChIKey-constitution rule created ~1 group per compound
    (1156 groups for 1,156 toxicity compounds), making grouped splitting
    behave like a random split. Acyclic molecules reduce to an empty
    scaffold; fall back to constitution so they don't collapse into one
    giant group.
    """
    if smiles is None:
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        core = MurckoScaffold.MakeScaffoldGeneric(
            MurckoScaffold.GetScaffoldForMol(mol)
        )
        smi = Chem.MolToSmiles(core)
        return smi if smi else "ACYCLIC_" + Chem.MolToInchiKey(mol).split("-")[0]
    except Exception:
        return "ACYCLIC_" + Chem.MolToInchiKey(mol).split("-")[0]


def clean_descriptor_matrix(df, descriptor_cols, impute_medians=None, inplace=False):
    """Robust descriptor cleaning ported from refinedd_code.ipynb.

    - Replaces inf with NaN
    - Treats extreme-magnitude finite values (|x| > 1e10) as missing (RDKit's
      Ipc descriptor can overflow float32 during fitting otherwise)
    - During TRAINING (impute_medians=None): drops columns that are >5% missing,
      then imputes remaining NaN with the column median. Returns the kept
      columns and the median dict so they can be reused at prediction time.
    - During PREDICTION (impute_medians=dict): reduces to exactly the kept
      columns and fills with the TRAINING medians (never recomputes).

    ``inplace=True`` mutates ``df`` directly (used by training, where the raw
    frame is discarded afterwards) so cleaning a large matrix doesn't allocate
    another full-size copy.

    Returns (X_clean, keep_cols, medians).
    """
    X = df if inplace else df[descriptor_cols]
    SAFE_MAX = 1e10
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Boolean comparisons (1 byte/elem) instead of abs() (8 bytes/elem) keep the
    # temporary mask small on wide feature matrices.
    X.mask((X > SAFE_MAX) | (X < -SAFE_MAX), inplace=True)

    if impute_medians is None:
        nan_frac = X.isna().mean()
        keep_cols = nan_frac[nan_frac <= 0.05].index.tolist()
        if not keep_cols:
            keep_cols = descriptor_cols[:1]  # never return an empty feature set
        if inplace:
            X.drop(columns=[c for c in X.columns if c not in keep_cols], inplace=True)
        else:
            X = X[keep_cols]
        medians = X.median().to_dict()
        X.fillna(medians, inplace=True)
        return X, keep_cols, medians
    else:
        keep_cols = list(impute_medians.keys())
        X = X[keep_cols]
        X.fillna(impute_medians, inplace=True)
        return X, keep_cols, impute_medians


if __name__ == "__main__":
    main()
