"""
app.py — Flask Web Application
===============================
Web interface for the CRABLOX ML pipeline.
Research focus: Predicting plant compound activity against OXA-23 
β-lactamase (antibiotic resistance enzyme) and toxicity to humans.

Students can:
  - Upload training data (CSV) → train models → view graphs & metrics
  - Upload prediction data (CSV) → get predictions → download results

Run:
    python3 app.py
    Then open http://localhost:5001 in a browser.
"""

import io
import os
import json
import time
import uuid
import threading
import functools
from pathlib import Path
from datetime import datetime

# ── Cap BLAS/OpenMP threads BEFORE numpy/rdkit are imported ────────────────
# RDKit + numpy are not thread/fork-safe under gunicorn's workers. Letting
# them spawn many threads inside forked workers causes random crashes (e.g.
# "An = numpy.dot(A, Bn)" aborts) and slows down single training requests.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Load .env file if present (python-dotenv is optional — falls back to env vars)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, send_file, session, jsonify, Response, stream_with_context,
)
from werkzeug.utils import secure_filename
from werkzeug.middleware.proxy_fix import ProxyFix
from flask_login import (
    LoginManager, UserMixin, login_user, logout_user,
    login_required, current_user
)

# ── Import our ML modules ───────────────────────────────────────────────────
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, AllChem
from rdkit.Chem import Descriptors
from extract_features import (
    parse_smiles_column,
    create_molecules,
    compute_all_rdkit_descriptors,
    compute_topological_indices,
    compute_features_in_batches,
    clean_descriptor_matrix,
    scaffold_id,
)
import robustness as robustness_mod
from train_common import (
    split_features_and_label,
    train_random_forest,
    evaluate_model,
    save_model,
    save_model_with_metadata,
    align_features_for_model,
    calibrated_estimator,
)
from ai_explainer import is_available as ai_is_available, explain_stream
from plant_predict import search_plant_compounds, search_by_species_and_activity

# ── Import database module ──────────────────────────────────────────────────
from database import init_db, close_db, create_default_admin, User

# ── App Setup ───────────────────────────────────────────────────────────────

app = Flask(__name__, instance_relative_config=True)
# Trust the nginx reverse proxy's X-Forwarded-* headers so request.scheme,
# request.host, and external URLs are correct behind TLS termination.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
# Security: never fall back to a hardcoded session key. SECRET_KEY must come
# from the environment (.env); see .env.example.
_secret_key = os.environ.get("SECRET_KEY", "").strip()
if not _secret_key or _secret_key == "change-me-to-a-random-32-byte-hex-string":
    raise RuntimeError(
        "SECRET_KEY is missing or still set to the .env.example placeholder. "
        "Generate one with: python -c \"import secrets; print(secrets.token_hex(32))\" "
        "and add it to .env. Refusing to start with an insecure default."
    )
app.secret_key = _secret_key
app.config.update(
    SESSION_COOKIE_SECURE=True,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload
app.config["UPLOAD_FOLDER"] = Path(__file__).resolve().parent / "uploads"
app.config["MODEL_FOLDER"] = Path(__file__).resolve().parent / "models"
app.config["OUTPUT_FOLDER"] = Path(__file__).resolve().parent / "outputs"
app.config["SESSION_FOLDER"] = Path(__file__).resolve().parent / "sessions"
app.config["AVATAR_FOLDER"] = Path(app.instance_path) / "avatars"

for folder in ["UPLOAD_FOLDER", "MODEL_FOLDER", "OUTPUT_FOLDER", "SESSION_FOLDER", "AVATAR_FOLDER"]:
    app.config[folder].mkdir(parents=True, exist_ok=True)

# ── Flask-Login Setup ───────────────────────────────────────────────────────
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "info"

@login_manager.user_loader
def load_user(user_id):
    return User.get(int(user_id))

# Initialize database and create default admin
with app.app_context():
    init_db()
    create_default_admin()

# Register database teardown
app.teardown_appcontext(close_db)

@app.context_processor
def inject_global_template_vars():
    """Make admin-facing counts available to every template."""
    pending_count = None
    try:
        if current_user.is_authenticated and current_user.role == "admin":
            pending_count = User.count_pending()
    except Exception:
        pending_count = None
    return {"pending_count": pending_count}

for folder in ["UPLOAD_FOLDER", "MODEL_FOLDER", "OUTPUT_FOLDER", "SESSION_FOLDER"]:
    app.config[folder].mkdir(parents=True, exist_ok=True)


def cleanup_old_sessions(max_age_hours: int = 24):
    """Delete session folders older than max_age_hours to free disk space."""
    import shutil
    import time
    session_root = app.config["SESSION_FOLDER"]
    if not session_root.exists():
        return
    now = time.time()
    cutoff = now - (max_age_hours * 3600)
    deleted = 0
    for child in session_root.iterdir():
        if child.is_dir():
            try:
                mtime = child.stat().st_mtime
                if mtime < cutoff:
                    shutil.rmtree(child)
                    deleted += 1
            except Exception:
                pass
    if deleted:
        print(f"  🧹 Cleaned up {deleted} old session(s) older than {max_age_hours}h")


# Run cleanup on startup
cleanup_old_sessions()

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_session_dir() -> Path:
    """Each browser session gets its own folder for outputs."""
    sid = session.get("session_id")
    if not sid:
        sid = uuid.uuid4().hex[:12]
        session["session_id"] = sid
    d = app.config["SESSION_FOLDER"] / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Background training jobs ──────────────────────────────────────────────────
# Training (especially with hyper-parameter tuning) can run far longer than the
# gunicorn worker timeout. We offload it to a background thread and persist job
# state to a JSON file inside the session folder so ANY worker can serve status
# polls / results (gunicorn runs multiple workers, no shared memory).

def _job_path(job_id: str, sess_dir: Path | None = None) -> Path:
    if sess_dir is None:
        sess_dir = get_session_dir()
    return Path(sess_dir) / f"job_{job_id}.json"


_JOB_FILE_LOCK = threading.Lock()


def _write_job(job_id: str, sess_dir: Path | None = None, **fields):
    """Merge `fields` into the job JSON file (atomic-ish: write temp then rename).

    A lock is held because the training thread and its heartbeat thread can
    write different fields at the same time.
    """
    with _JOB_FILE_LOCK:
        p = _job_path(job_id, sess_dir)
        data = {}
        if p.exists():
            try:
                data = json.loads(p.read_text())
            except Exception:
                data = {}
        data.update(fields)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, default=_json_default))
        tmp.replace(p)


def _read_job(job_id: str, sess_dir: Path | None = None) -> dict:
    p = _job_path(job_id, sess_dir)
    if not p.exists():
        return {"status": "missing"}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {"status": "missing"}


def _json_default(o):
    """Convert numpy / pandas / Path objects so job state is JSON-serializable."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, pd.Series):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _coerce_context(ctx: dict) -> dict:
    """Recursively coerce numpy types in a render context to native Python."""
    return json.loads(json.dumps(ctx, default=_json_default))


def fig_to_b64(fig) -> str:
    """Convert a matplotlib figure to a base64 PNG string for inline HTML."""
    import base64
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def mol_to_b64(mol) -> str | None:
    """Convert an RDKit Mol object to a base64 PNG string."""
    import base64
    if mol is None:
        return None
    try:
        img = Draw.MolToImage(mol, size=(250, 150))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception:
        return None


def list_available_models() -> dict:
    """Scan models/ folder and return {model_name: {activity: path, toxicity: path}}."""
    models = {}
    model_dir = app.config["MODEL_FOLDER"]
    if not model_dir.exists():
        return models
    for f in sorted(model_dir.iterdir()):
        if f.suffix == ".pkl":
            name = f.stem  # e.g., "activity_library1" or "toxicity_default"
            if name.startswith("activity_"):
                model_name = name[9:]  # after "activity_"
                models.setdefault(model_name, {})["activity"] = str(f)
            elif name.startswith("toxicity_"):
                model_name = name[9:]  # after "toxicity_"
                models.setdefault(model_name, {})["toxicity"] = str(f)
    return models


# ── Model ownership tracking ────────────────────────────────────────────────

MODEL_OWNERS_FILE = "owners.json"
PROTECTED_MODELS = {"default", "legacy"}


def get_model_owners() -> dict:
    """Load {model_name: owner_username} from models/owners.json."""
    path = app.config["MODEL_FOLDER"] / MODEL_OWNERS_FILE
    if not path.exists():
        return {}
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_model_owner(model_name: str, owner: str):
    """Record who owns a trained model in models/owners.json."""
    path = app.config["MODEL_FOLDER"] / MODEL_OWNERS_FILE
    owners = get_model_owners()
    owners[model_name] = owner
    with open(path, "w") as f:
        json.dump(owners, f, indent=2)


def model_owner(model_name: str) -> str:
    """Return the owner username for a model.

    Models without recorded ownership are attributed to 'admin'
    (pre-existing / starter models), so regular users can't delete them.
    """
    owners = get_model_owners()
    return owners.get(model_name, "admin")


def can_delete_model(model_name: str, user) -> bool:
    """Whether a user may delete a given model.

    Admins can delete anything. Regular users can only delete their own,
    non-protected models.
    """
    if user.role == "admin":
        return True
    if model_name.lower() in PROTECTED_MODELS:
        return False
    return model_owner(model_name) == user.username


def canonicalize_smiles(smi: str) -> str | None:
    """Return the RDKit-canonical form of a SMILES string, or None if invalid.

    Canonicalization lets us detect structurally identical molecules even when
    they were written with different (non-identical) SMILES strings.
    """
    try:
        mol = Chem.MolFromSmiles(str(smi))
        return Chem.MolToSmiles(mol) if mol is not None else None
    except Exception:
        return None


# ── Training-data manifests (for appending to existing models) ─────────────
# Each trained model gets a sidecar JSON listing the exact compounds used to
# train it. Without this, an uploaded CSV cannot be checked against what the
# existing model already knows.

MANIFEST_VERSION = 1


def manifest_path(task_key: str, model_name: str) -> Path:
    return app.config["MODEL_FOLDER"] / f"{task_key}_{model_name}.train.json"


def load_training_manifest(task_key: str, model_name: str) -> dict | None:
    """Return the stored training manifest for a model, or None."""
    p = manifest_path(task_key, model_name)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("version") != MANIFEST_VERSION:
        return None
    if not isinstance(data.get("records"), list):
        return None
    return data


def save_training_manifest(task_key: str, model_name: str, label_col: str, records: list) -> Path:
    """Persist the compound records a model was trained on."""
    p = manifest_path(task_key, model_name)
    payload = {
        "version": MANIFEST_VERSION,
        "task": task_key,
        "model_name": model_name,
        "label_col": label_col,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "n_rows": len(records),
        "records": records,
    }
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")))
    tmp.replace(p)
    return p


def parent_smiles(smiles) -> str | None:
    """Canonical SMILES of the largest fragment (desalted parent structure).

    Used for train/screen overlap checks, matching the students' notebook:
    salts and multi-component SMILES are compared by their parent structure.
    """
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        mol = max(frags, key=lambda f: f.GetNumHeavyAtoms())
    return Chem.MolToSmiles(mol)


def load_training_parents(task_key: str, model_name: str) -> set | None:
    """Parent structures used by a model, or None if no manifest exists."""
    manifest = load_training_manifest(task_key, model_name)
    if manifest is None:
        return None
    parents = set()
    for r in manifest["records"]:
        p = r.get("parent") or parent_smiles(r.get("smiles", ""))
        if p:
            parents.add(p)
    return parents


def find_train_screen_overlap(df, smiles_col, selected_model, tasks):
    """Find uploaded compounds whose desalted parent structure is in a model's
    stored training set. Returns [(task, [compound_id, ...]), ...].

    Mirrors the students' notebook train/screen overlap guard: such compounds
    are recall, not prediction, and would dominate the Top-15 ranking.
    """
    overlaps = []
    if not smiles_col:
        return overlaps
    parents = df[smiles_col].apply(parent_smiles)
    ids = (
        df["Compound_ID"].astype(str).tolist()
        if "Compound_ID" in df.columns
        else [str(i) for i in df.index]
    )
    for task in tasks:
        train_parents = load_training_parents(task, selected_model)
        if train_parents is None:
            continue
        mask = parents.isin(train_parents).to_numpy()
        if mask.any():
            overlaps.append((task, [ids[i] for i in np.flatnonzero(mask)]))
    return overlaps


def warn_missing_overlap_manifests(tasks, selected_model):
    """Warn (flash) when a selected model has no manifest to check against."""
    missing = [t for t in tasks if load_training_parents(t, selected_model) is None]
    for task in missing:
        flash(
            f"⚠️ No training-data manifest for the '{task}' model '{selected_model}' — "
            "train/screen overlap could not be checked.",
            "error",
        )
    return missing


_AD_FP_CACHE: dict = {}


def morgan_fp(smiles, radius: int = 2, n_bits: int = 2048):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def _training_fps(task_key: str, model_name: str, radius: int = 2, n_bits: int = 2048):
    key = (task_key, model_name, radius, n_bits)
    if key in _AD_FP_CACHE:
        return _AD_FP_CACHE[key]
    manifest = load_training_manifest(task_key, model_name)
    fps = []
    if manifest is not None:
        for r in manifest["records"]:
            fp = morgan_fp(r.get("smiles", ""), radius, n_bits)
            if fp is not None:
                fps.append(fp)
    fps = fps or None
    _AD_FP_CACHE[key] = fps
    return fps


def applicability_columns(df, smiles_col, task_key, model_name, threshold: float = 0.30):
    """Applicability-domain columns (students' notebook ver3 AD-lite).

    Returns None when the selected model has no training manifest. Identity
    matches are already blocked by the overlap guard; the Tanimoto column
    still flags close analogues and full extrapolation.
    """
    train_fps = _training_fps(task_key, model_name)
    if not train_fps:
        return None
    manifest = load_training_manifest(task_key, model_name)
    train_parents = {
        p for p in (
            r.get("parent") or parent_smiles(r.get("smiles", ""))
            for r in manifest["records"]
        ) if p
    }

    sims = []
    for s in df[smiles_col].tolist():
        fp = morgan_fp(s)
        if fp is None:
            sims.append(np.nan)
        else:
            sims.append(float(max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))))
    sims = pd.Series(sims, index=df.index)
    parents = df[smiles_col].apply(parent_smiles)
    return {
        "Max_Train_Similarity": sims.round(4),
        "In_Applicability_Domain": (sims >= threshold).fillna(False).astype(bool),
        "Identical_to_Training": parents.isin(train_parents),
    }


def build_training_records(
    frame: pd.DataFrame,
    smiles_col: str,
    label_col: str,
    canon_list: list | None = None,
) -> list:
    """Build manifest records for the valid rows of a training frame."""
    labels = pd.to_numeric(frame[label_col], errors="coerce").tolist()
    smiles = frame[smiles_col].astype(str).tolist()
    ids = (
        frame["Compound_ID"].astype(str).tolist()
        if "Compound_ID" in frame.columns
        else [""] * len(frame)
    )
    if canon_list is None:
        canon_list = [canonicalize_smiles(s) for s in smiles]
    records = []
    for sid, smi, lab, canon in zip(ids, smiles, labels, canon_list):
        if canon is None or pd.isna(lab):
            continue
        records.append({
            "id": sid or "",
            "smiles": smi,
            "canon": canon,
            "parent": parent_smiles(smi),
            "label": int(lab),
        })
    return records


def describe_compounds(frame: pd.DataFrame, smiles_col: str, indices, limit: int = 8) -> str:
    """Short human-readable identity list for notifications."""
    parts = []
    for i in list(indices)[:limit]:
        smi = str(frame.at[i, smiles_col])[:28] if smiles_col in frame.columns else ""
        rid = str(frame.at[i, "Compound_ID"]) if "Compound_ID" in frame.columns else ""
        parts.append(f"{rid or 'row'} ({smi})")
    extra = len(list(indices)) - len(parts)
    suffix = f", … {extra} more" if extra > 0 else ""
    return ", ".join(parts) + suffix


def dedup_by_canonical_smiles(df: pd.DataFrame, smiles_col: str, keep: str = "first") -> tuple[pd.DataFrame, int]:
    """Deduplicate rows whose SMILES are structurally identical.

    Compares RDKit-canonical SMILES rather than raw text, so equivalent
    representations of the same molecule count as duplicates. Rows with
    unparseable SMILES are kept here (they are reported/dropped later by
    create_molecules). Returns (deduplicated_df, number_of_duplicates_removed).
    """
    canon = df[smiles_col].map(canonicalize_smiles)
    dupes = canon.duplicated(keep=keep) & canon.notna()
    out = df[~dupes].reset_index(drop=True)
    return out, int(dupes.sum())


def classify_compound(mol) -> str:
    """Classify a molecule into chemical categories from its structure."""
    if mol is None:
        return "Unknown"
    tags = []
    mol_noh = Chem.RemoveHs(mol)
    arom_atoms = sum(1 for a in mol_noh.GetAtoms() if a.GetIsAromatic())
    if arom_atoms > 0:
        tags.append("Aromatic" if arom_atoms > 3 else "Small aromatic")
    rings = mol_noh.GetRingInfo().NumRings()
    if rings > 0 and not arom_atoms:
        tags.append("Cyclic")
    halogens = {"F": "Fluorinated", "Cl": "Chlorinated", "Br": "Brominated", "I": "Iodinated"}
    for a in mol_noh.GetAtoms():
        sym = a.GetSymbol()
        if sym in halogens:
            tags.append(halogens[sym])
            break
    if arom_atoms > 0:
        ring_atoms = mol_noh.GetRingInfo().AtomRings()
        hetero = any(any(mol_noh.GetAtomWithIdx(i).GetAtomicNum() not in (6,) for i in ring) for ring in ring_atoms)
        if hetero:
            tags.append("Heterocycle")
    acid = Chem.MolFromSmarts("C(=O)[OH]")
    if acid and mol_noh.HasSubstructMatch(acid):
        tags.append("Acid")
    amine = Chem.MolFromSmarts("[NX3;!$(NC=O)]")
    if amine and mol_noh.HasSubstructMatch(amine):
        tags.append("Amine")
    alcohol = Chem.MolFromSmarts("[OX2H]")
    if alcohol and mol_noh.HasSubstructMatch(alcohol):
        tags.append("Alcohol/Phenol" if arom_atoms > 0 else "Alcohol")
    ester = Chem.MolFromSmarts("C(=O)O[!H]")
    if ester and mol_noh.HasSubstructMatch(ester):
        tags.append("Ester")
    carbonyl = Chem.MolFromSmarts("[CX3](=O)[#6]")
    if carbonyl and mol_noh.HasSubstructMatch(carbonyl) and "Ester" not in tags and "Acid" not in tags:
        tags.append("Ketone/Aldehyde")
    if rings == 0:
        heavy = mol_noh.GetNumAtoms()
        carbons = sum(1 for a in mol_noh.GetAtoms() if a.GetAtomicNum() == 6)
        if carbons > 4 and carbons / max(heavy, 1) > 0.8:
            tags.append("Alkane")
    if not tags:
        tags.append("Small molecule")
    # Clean up: "Acid" supersedes "Alcohol" (COOH is not a free alcohol)
    if "Acid" in tags and "Alcohol" in tags:
        tags.remove("Alcohol")
    return " | ".join(tags)


# ═══════════════════════════════════════════════════════════════════════════════
#  AUTH ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

def admin_required(f):
    """Decorator — restrict a route to admin users."""
    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            return login_manager.unauthorized()
        if current_user.role != "admin":
            flash("You do not have permission to access this page.", "error")
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    return wrapped


@app.route("/login", methods=["GET", "POST"])
def login():
    """User login page."""
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Please enter both username and password.", "error")
            return render_template("login.html")

        user = User.get_by_username(username)
        if user and user.check_password(password):
            if not user.approved:
                flash(
                    "Your account is pending admin approval. "
                    "You will be able to log in once an administrator approves your registration.",
                    "info"
                )
                return render_template("login.html")
            login_user(user)
            flash(f"Welcome back, {username}!", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("index"))
        else:
            flash("Invalid username or password.", "error")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    """User registration page. New accounts require admin approval."""
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if not username or not password:
            flash("Please enter both username and password.", "error")
            return render_template("register.html")

        if password != confirm:
            flash("Passwords do not match.", "error")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template("register.html")

        try:
            # Self-registered users are created as pending (approved=False)
            user = User.create(username, password, role="user", approved=False)
            flash(
                "Registration submitted! An administrator must approve your account "
                "before you can log in.",
                "success"
            )
            return redirect(url_for("login"))
        except ValueError as e:
            flash(str(e), "error")

    return render_template("register.html")


@app.route("/logout")
@login_required
def logout():
    """Log out the current user."""
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ── ADMIN — USER MANAGEMENT ─────────────────────────────────────────────────

@app.route("/admin/users")
@admin_required
def admin_users():
    """Admin page: list all users and manage approvals."""
    users = User.list_all()
    pending_count = User.count_pending()
    return render_template(
        "admin_users.html",
        users=users,
        pending_count=pending_count,
        current_uid=current_user.id,
    )


@app.route("/admin/users/<int:user_id>/approve", methods=["POST"])
@admin_required
def admin_approve_user(user_id):
    """Approve a pending user registration."""
    if user_id == current_user.id:
        flash("You cannot approve your own account.", "error")
        return redirect(url_for("admin_users"))
    User.set_approved(user_id, True)
    flash(f"User #{user_id} approved.", "success")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/<int:user_id>/reject", methods=["POST"])
@admin_required
def admin_reject_user(user_id):
    """Reject / suspend a user (sets approved=False)."""
    if user_id == current_user.id:
        flash("You cannot reject your own account.", "error")
        return redirect(url_for("admin_users"))
    User.set_approved(user_id, False)
    flash(f"User #{user_id} rejected.", "info")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/<int:user_id>/delete", methods=["POST"])
@admin_required
def admin_delete_user(user_id):
    """Delete a user account."""
    if user_id == current_user.id:
        flash("You cannot delete your own account.", "error")
        return redirect(url_for("admin_users"))
    User.delete(user_id)
    flash(f"User #{user_id} deleted.", "success")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/<int:user_id>/team", methods=["POST"])
@admin_required
def admin_toggle_team(user_id):
    """Toggle whether a user is shown on the public Team page."""
    if user_id == current_user.id:
        flash("You cannot change your own team membership.", "error")
        return redirect(url_for("admin_users"))
    user = User.get(user_id)
    if not user:
        flash("User not found.", "error")
        return redirect(url_for("admin_users"))
    User.set_team(user_id, not user.is_team)
    action = "added to" if not user.is_team else "removed from"
    flash(f"'{user.username}' {action} the team.", "success")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/<int:user_id>/role/<role>", methods=["POST"])
@admin_required
def admin_set_role(user_id, role):
    """Promote a user to admin, or demote an admin back to user.

    Admins can approve/reject registered users and manage the site.
    """
    if role not in ("admin", "user"):
        flash("Invalid role.", "error")
        return redirect(url_for("admin_users"))
    if user_id == current_user.id:
        flash("You cannot change your own role.", "error")
        return redirect(url_for("admin_users"))

    target = User.get(user_id)
    if not target:
        flash("User not found.", "error")
        return redirect(url_for("admin_users"))

    if target.role == role:
        flash(f"'{target.username}' already has the '{role}' role.", "info")
        return redirect(url_for("admin_users"))

    # Prevent demoting the last remaining admin (avoid lockout)
    if target.role == "admin" and role == "user" and User.count_admins() <= 1:
        flash("Cannot demote the last remaining admin.", "error")
        return redirect(url_for("admin_users"))

    User.set_role(user_id, role)
    action = "promoted to admin" if role == "admin" else "demoted to user"
    flash(f"'{target.username}' was {action}.", "success")
    return redirect(url_for("admin_users"))


# ── TEAM PAGE & PROFILES ───────────────────────────────────────────────────

@app.route("/team")
def team():
    """Public page showing the student team members and their profiles."""
    members = User.list_team()
    return render_template("team.html", members=members)


@app.route("/profile", methods=["POST"])
@login_required
def update_profile():
    """Update the current user's profile (name, course, bio, avatar)."""
    full_name = request.form.get("full_name", "").strip()
    course = request.form.get("course", "").strip()
    bio = request.form.get("bio", "").strip()

    avatar_file = request.files.get("avatar")
    avatar_name = current_user.avatar  # keep existing by default

    if avatar_file and avatar_file.filename:
        if not allowed_image(avatar_file.filename):
            flash("Please upload an image file (PNG, JPG, GIF, or WebP).", "error")
            return redirect(url_for("settings"))
        # Secure filename + save as <user_id><ext> in the avatars folder
        ext = Path(avatar_file.filename).suffix.lower()
        avatar_name = f"user{current_user.id}{ext}"
        avatar_path = app.config["AVATAR_FOLDER"] / avatar_name
        # Remove any old avatar with a different extension
        for old in app.config["AVATAR_FOLDER"].glob(f"user{current_user.id}.*"):
            if old.name != avatar_name:
                try:
                    old.unlink()
                except OSError:
                    pass
        avatar_file.save(str(avatar_path))

    User.update_profile(current_user.id, full_name=full_name, course=course,
                        bio=bio, avatar=avatar_name)
    flash("Profile updated successfully!", "success")
    return redirect(url_for("settings"))


@app.route("/change-password", methods=["POST"])
@login_required
def change_password():
    """Let the current user change their own password."""
    current = request.form.get("current_password", "")
    new_password = request.form.get("new_password", "")
    confirm = request.form.get("confirm_password", "")

    if not current or not new_password:
        flash("Please fill in all password fields.", "error")
        return redirect(url_for("settings"))

    if new_password != confirm:
        flash("New passwords do not match.", "error")
        return redirect(url_for("settings"))

    if len(new_password) < 6:
        flash("New password must be at least 6 characters.", "error")
        return redirect(url_for("settings"))

    # Verify the current password before changing it
    user = User.get_by_username(current_user.username)
    if not user or not user.check_password(current):
        flash("Your current password is incorrect.", "error")
        return redirect(url_for("settings"))

    User.change_password(current_user.id, new_password)
    flash("Password changed successfully!", "success")
    return redirect(url_for("settings"))


@app.route("/avatar/<int:user_id>")
def avatar(user_id):
    """Serve a user's avatar image, or a 204 if none exists."""
    user = User.get(user_id)
    if not user or not user.avatar:
        return "", 204
    path = app.config["AVATAR_FOLDER"] / user.avatar
    if not path.exists():
        return "", 204
    return send_file(path)


def allowed_image(filename: str) -> bool:
    """Check if a filename has an allowed image extension."""
    return "." in filename and \
        filename.rsplit(".", 1)[1].lower() in {"png", "jpg", "jpeg", "gif", "webp"}


def sniff_image_mime(data: bytes, declared: str | None = None) -> str:
    """Best-effort image MIME type from magic bytes.

    Uploaded photos are embedded as data: URIs; assuming JPEG made PNG/WebP
    uploads render as broken images, so sniff the actual bytes.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return declared or "image/jpeg"


# ═══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Landing page — public. No login required to view.

    The page is a standalone rebuild of the CRABLOX website redesign and
    links out to the four tools; those routes prompt for login themselves.
    """
    return render_template("landing.html")


# ── TRAIN ROUTE ─────────────────────────────────────────────────────────────

@app.route("/train", methods=["GET", "POST"])
@login_required
def train():
    """
    GET:  Show the training upload form.
    POST: Validate the upload quickly, then offload the (potentially long)
          training to a background thread and redirect to a live status page.
    """
    if request.method == "GET":
        return render_template("train.html")

    # ── POST: handle upload ──
    file = request.files.get("dataset")
    if not file or file.filename == "":
        flash("Please select a file to upload.", "error")
        return redirect(url_for("train"))

    if not allowed_file(file.filename):
        flash("Only CSV and Excel (.xlsx) files are allowed.", "error")
        return redirect(url_for("train"))

    train_activity = request.form.get("task_activity") == "activity"
    train_toxicity = request.form.get("task_toxicity") == "toxicity"
    custom_task_name = request.form.get("task_name", "").strip()

    if not train_activity and not train_toxicity:
        flash("Select at least one task to train.", "error")
        return redirect(url_for("train"))

    tune = request.form.get("tune") == "on"
    append_to_existing = request.form.get("append") == "on"
    run_robustness = request.form.get("robustness") == "on"

    sess_dir = get_session_dir()
    filename = secure_filename(file.filename)
    upload_path = sess_dir / filename
    file.save(str(upload_path))

    # ── Quick validation (fast, before we hand off to the background thread) ──
    # Read only a few rows: this runs inside the request, so loading a large
    # CSV/Excel fully just to inspect its header needlessly spikes memory.
    is_csv = upload_path.suffix.lower() == ".csv"
    try:
        head = pd.read_csv(upload_path, nrows=5) if is_csv else pd.read_excel(upload_path, nrows=5)
    except Exception as e:
        flash(f"Could not read file: {e}", "error")
        return redirect(url_for("train"))

    try:
        smiles_col = parse_smiles_column(head)
    except ValueError:
        flash("No SMILES column found in the uploaded file.", "error")
        return redirect(url_for("train"))

    model_name = request.form.get("model_name", "default").strip().lower()
    model_name = "".join(c for c in model_name if c.isalnum() or c in "_-") or "default"

    act_label = request.form.get("label_col", "").strip() or "Activity_Label"
    tox_label = request.form.get("label_col", "").strip() or "Toxicity_Label"

    available_cols = set(head.columns)
    missing_labels = []
    if train_activity and act_label not in available_cols:
        missing_labels.append(f"Activity_Label (needed for activity task)")
    if train_toxicity and tox_label not in available_cols:
        missing_labels.append(f"Toxicity_Label (needed for toxicity task)")
    if missing_labels:
        flash(
            f"Missing label column(s): {', '.join(missing_labels)}. "
            f"Available columns: {', '.join(sorted(available_cols))}",
            "error",
        )
        return redirect(url_for("train"))

    # ── Launch background job ──
    job_id = uuid.uuid4().hex[:12]
    _write_job(job_id, status="running", stage="Queued…", messages=[], result=None,
               heartbeat=time.time())
    params = dict(
        job_id=job_id,
        sess_dir=str(sess_dir),
        upload_path=str(upload_path),
        filename=filename,
        train_activity=train_activity,
        train_toxicity=train_toxicity,
        custom_task_name=custom_task_name,
        tune=tune,
        append_to_existing=append_to_existing,
        run_robustness=run_robustness,
        model_name=model_name,
        act_label=act_label,
        tox_label=tox_label,
        username=current_user.username,
    )
    t = threading.Thread(target=run_training_job, kwargs=params, daemon=True)
    t.start()
    return redirect(url_for("train_status", job_id=job_id))


def run_training_job(
    job_id, sess_dir, upload_path, filename, train_activity, train_toxicity,
    custom_task_name, tune, model_name, act_label, tox_label, username,
    append_to_existing=False, run_robustness=False,
):
    """
    Heavy training work, run in a background thread. Writes progress + the final
    render context to the job JSON file so any gunicorn worker can serve it.
    Mirrors the previous synchronous train() logic.
    """
    sess_dir = Path(sess_dir)
    upload_path = Path(upload_path)
    messages = []

    def msg(text, level="info"):
        messages.append({"level": level, "text": text})
        _write_job(job_id, sess_dir=sess_dir, status="running", stage=text, messages=list(messages))

    # Heartbeat: training runs in a daemon thread inside ONE gunicorn worker.
    # If that worker is recycled (max-requests, deploy, OOM kill) the thread
    # dies silently and the job would sit at "running" forever. This timestamp
    # lets any worker notice the orphaned job and mark it interrupted.
    stop_heartbeat = threading.Event()

    def _heartbeat():
        _write_job(job_id, sess_dir=sess_dir, heartbeat=time.time())
        while not stop_heartbeat.wait(30):
            _write_job(job_id, sess_dir=sess_dir, heartbeat=time.time())

    threading.Thread(target=_heartbeat, daemon=True).start()

    try:
        is_csv = upload_path.suffix.lower() == ".csv"
        df = pd.read_csv(upload_path) if is_csv else pd.read_excel(upload_path)
        smiles_col = parse_smiles_column(df)
        if df.empty:
            msg("The uploaded file contains no data rows.", "error")
            _write_job(job_id, sess_dir=sess_dir, status="error",
                       stage="Empty dataset", messages=list(messages))
            return
        df = df.reset_index(drop=True)

        # ── Duplicate detection ──
        dupes = df[smiles_col].duplicated()
        if dupes.any():
            dup_count = dupes.sum()
            conflicts = 0
            activity_label_col = "Activity_Label" if "Activity_Label" in df.columns else None
            toxicity_label_col = "Toxicity_Label" if "Toxicity_Label" in df.columns else None
            for smi in df.loc[dupes, smiles_col].unique():
                rows = df[df[smiles_col] == smi]
                if activity_label_col and rows[activity_label_col].nunique() > 1:
                    conflicts += 1
                elif toxicity_label_col and rows[toxicity_label_col].nunique() > 1:
                    conflicts += 1
            if conflicts > 0:
                msg(
                    f"⚠️ Found {dup_count} duplicate SMILES, {conflicts} with conflicting labels. "
                    "Conflicting duplicates were removed. Review your data.",
                    "error",
                )
                conflict_smiles = set()
                for smi in df.loc[dupes, smiles_col].unique():
                    rows = df[df[smiles_col] == smi]
                    if activity_label_col and rows[activity_label_col].nunique() > 1:
                        conflict_smiles.add(smi)
                    elif toxicity_label_col and rows[toxicity_label_col].nunique() > 1:
                        conflict_smiles.add(smi)
                df = df[~df[smiles_col].isin(conflict_smiles)]
            else:
                msg(
                    f"ℹ️ Found {dup_count} duplicate SMILES with identical labels — kept first occurrence.",
                    "info",
                )
            df, canon_dup_count = dedup_by_canonical_smiles(df, smiles_col)
            if canon_dup_count:
                msg(
                    f"ℹ️ Removed {canon_dup_count} additional structurally-identical duplicate(s) "
                    "after label-conflict check.",
                    "info",
                )

        # Keep a contiguous index so positional duplicate bookkeeping and
        # manifest extraction stay aligned with the frame.
        df = df.reset_index(drop=True)

        # ── Append-to-existing-model preparation ────────────────────────────
        append_mode = bool(append_to_existing)
        append_notes = []
        external_act_label = act_label
        external_tox_label = tox_label

        if append_mode:
            requested_tasks = []
            if train_activity:
                requested_tasks.append(("activity", act_label))
            if train_toxicity:
                requested_tasks.append(("toxicity", tox_label))

            manifests = {}
            legacy_models = []
            for task_key, _ext in requested_tasks:
                manifest = load_training_manifest(task_key, model_name)
                manifests[task_key] = manifest
                pkl_path = app.config["MODEL_FOLDER"] / f"{task_key}_{model_name}.pkl"
                if manifest is None and pkl_path.exists():
                    legacy_models.append(task_key)

            if legacy_models:
                msg(
                    f"⚠️ The existing '{model_name}' model(s) for "
                    f"{', '.join(sorted(legacy_models))} were trained before training-data "
                    "tracking existed, so duplicates cannot be verified safely. Train the "
                    "model normally once (same name) to enable appending.",
                    "error",
                )
                _write_job(job_id, sess_dir=sess_dir, status="error",
                           stage="Cannot verify duplicates", messages=list(messages))
                return

            if not any(m is not None for m in manifests.values()):
                msg(
                    f"⚠️ No existing trained model named '{model_name}' was found to add data to. "
                    "Use a new model name, or train the model first.",
                    "error",
                )
                _write_job(job_id, sess_dir=sess_dir, status="error",
                           stage="Model not found", messages=list(messages))
                return

            internal_by_task = {"activity": "Activity_Label", "toxicity": "Toxicity_Label"}
            canon_series = df[smiles_col].map(canonicalize_smiles)
            dup_by_task: dict[str, np.ndarray] = {}

            for task_key, ext_label in requested_tasks:
                internal = internal_by_task[task_key]
                vals = (
                    pd.to_numeric(df[ext_label], errors="coerce")
                    if ext_label in df.columns
                    else pd.Series(np.nan, index=df.index)
                )
                manifest = manifests.get(task_key)
                if manifest is None:
                    df[internal] = vals
                    msg(
                        f"ℹ️ No existing '{task_key}' model found under '{model_name}' — this "
                        "task will be trained on the uploaded rows only.",
                        "info",
                    )
                    continue

                old_canons = {r.get("canon") for r in manifest["records"] if r.get("canon")}
                dup_mask = canon_series.isin(old_canons).fillna(False).to_numpy()
                dup_by_task[task_key] = dup_mask
                df[internal] = vals.where(~pd.Series(dup_mask, index=df.index))
                n_dup = int(dup_mask.sum())
                if n_dup:
                    listing = describe_compounds(df, smiles_col, np.flatnonzero(dup_mask))
                    note = (f"{n_dup} uploaded row(s) already exist in the existing "
                            f"'{task_key}' model — skipped: {listing}")
                    msg(f"⚠️ {note}", "error")
                    append_notes.append(note)

            # A row only becomes fully redundant when EVERY selected task that has
            # an existing model already knows it.
            all_dup = np.ones(len(df), dtype=bool)
            for task_key, _ext in requested_tasks:
                if task_key in dup_by_task:
                    all_dup &= dup_by_task[task_key]
                else:
                    all_dup &= False
            if all_dup.any():
                n_all = int(all_dup.sum())
                msg(
                    f"ℹ️ {n_all} uploaded row(s) are duplicates of every selected existing "
                    "model and were dropped.",
                    "info",
                )
                append_notes.append(f"Dropped {n_all} row(s) duplicated across all selected models.")
                df = df[~all_dup].reset_index(drop=True)

            n_new_rows = len(df)

            # Merge the compounds the existing models were trained on. The
            # same structure used by several tasks becomes ONE row carrying
            # both labels, so the combined dataset isn't double-counted.
            old_rows: dict[str, dict] = {}
            old_order: list[str] = []
            for task_key, _ext in requested_tasks:
                manifest = manifests.get(task_key)
                if not manifest:
                    continue
                internal = internal_by_task[task_key]
                for r in manifest["records"]:
                    canon = r.get("canon")
                    if not canon:
                        continue
                    if canon not in old_rows:
                        old_rows[canon] = {
                            "Compound_ID": r.get("id", ""),
                            smiles_col: r.get("smiles", ""),
                            "Activity_Label": np.nan,
                            "Toxicity_Label": np.nan,
                        }
                        old_order.append(canon)
                    old_rows[canon][internal] = int(r["label"])
                msg(
                    f"ℹ️ Loaded {len(manifest['records']):,} compound(s) previously "
                    f"used by the '{task_key}' model.",
                    "info",
                )

            if old_order:
                old_df = pd.DataFrame([old_rows[c] for c in old_order])
                df = pd.concat([old_df, df], ignore_index=True)

            # Drop original custom label columns; tasks now use standard names.
            external_cols = [
                c for _t, c in requested_tasks
                if c not in ("Activity_Label", "Toxicity_Label")
            ]
            df = df.drop(columns=[c for c in external_cols if c in df.columns])

            if train_activity:
                act_label = "Activity_Label"
            if train_toxicity:
                tox_label = "Toxicity_Label"

            if n_new_rows == 0:
                msg("All uploaded compounds already exist in the selected model(s) — nothing to add.", "info")
                result_ctx = dict(
                    tasks=[], task_labels=[], all_metrics={}, all_graphs={},
                    all_best_params=None, n_samples=0, n_features=0, tune=tune,
                    model_name=model_name, dataset_preview=[], dataset_columns=[],
                    overwritten=False, export_files={}, append_notes=append_notes,
                    append=True,
                )
                _write_job(job_id, sess_dir=sess_dir, status="done", stage="Done",
                           messages=list(messages), result=_coerce_context(result_ctx))
                return

        msg("Parsing molecules and computing RDKit descriptors…")
        batch_size = int(os.environ.get("CRABLOX_DESC_BATCH_SIZE", "1000"))

        _last_report = 0

        def _desc_progress(done, total, failed):
            # Keep the status page moving during the long extraction phase,
            # without rewriting the job file after every single batch.
            nonlocal _last_report
            if done - _last_report >= batch_size * 10 or done == total:
                _last_report = done
                msg(f"Descriptors: {done:,} / {total:,} compounds processed…")

        # Batched extraction keeps peak memory ~constant instead of holding an
        # explicit-H Mol object for every row at once (the old approach).
        feat_all, failed_count = compute_features_in_batches(
            df[smiles_col], batch_size=batch_size, progress=_desc_progress
        )
        if failed_count:
            msg(
                f"⚠️ {failed_count} of {len(feat_all)} SMILES failed to parse and were dropped. "
                "Check your CSV for invalid SMILES strings.",
                "error",
            )
        failed_mask = feat_all.isna().all(axis=1)
        if failed_mask.any():
            df = df[~failed_mask].reset_index(drop=True)
            feat_all = feat_all[~failed_mask].reset_index(drop=True)

        # inplace=True mutates feat_all directly (no second full-size copy).
        feat_clean, descriptor_cols, impute_medians = clean_descriptor_matrix(
            feat_all, feat_all.columns, inplace=True
        )

        meta_cols = {"Compound_ID", "Name", "Smiles", "mol"}
        keep_cols = [c for c in df.columns if c not in meta_cols]
        feats = pd.concat([df[keep_cols].reset_index(drop=True), feat_clean], axis=1)
        del feat_clean  # the concatenated frame is what we keep and reuse

        features_path = sess_dir / "features.csv"
        feats.to_csv(features_path, index=False)

        scaffold_groups = df[smiles_col].apply(scaffold_id).reset_index(drop=True)
        if scaffold_groups.isna().any():
            scaffold_groups = None

        tasks_to_train = []
        if train_activity:
            task_name = custom_task_name if custom_task_name else "activity"
            tasks_to_train.append(("activity", act_label, task_name))
        if train_toxicity:
            task_name = custom_task_name if custom_task_name else "toxicity"
            tasks_to_train.append(("toxicity", tox_label, task_name))

        # ── Pre-training data validation ──
        valid_tasks = []
        # Rows usable by EVERY selected task. Missing/invalid labels are removed
        # before training (previously they were reported but left in the data,
        # which made RandomForestClassifier.fit raise "y contains NaN").
        label_valid = pd.Series(True, index=df.index)
        for task_key, label_col, display_name in tasks_to_train:
            if label_col not in df.columns:
                msg(f"⚠️ Skipped '{display_name}': missing label column '{label_col}'.", "error")
                continue
            y_raw = df[label_col]
            y_num = pd.to_numeric(y_raw, errors="coerce")
            n_missing = int(y_raw.isna().sum())
            n_nonnum = int((y_num.isna() & y_raw.notna()).sum())
            if n_missing or n_nonnum:
                action = "ignored for this task" if append_mode else "dropped before training"
                msg(
                    f"⚠️ '{display_name}': {n_missing} missing and {n_nonnum} non-numeric "
                    f"label value(s) — these rows will be {action}.",
                    "error",
                )
            y_vals = y_num.dropna()
            classes = sorted(y_vals.unique().tolist())
            if classes != [0, 1]:
                msg(
                    f"⚠️ Skipped '{display_name}': expected binary labels {{0,1}} but found {classes}. "
                    "Convert labels to 0/1 and retry.",
                    "error",
                )
                continue
            n_pos = int((y_vals == 1).sum())
            n_neg = int((y_vals == 0).sum())
            n_total = n_pos + n_neg
            if n_pos == 0 or n_neg == 0:
                msg(
                    f"⚠️ Skipped '{display_name}': only one class present ({classes}) — a classifier "
                    "needs both classes. This is what caused the earlier 'Toxicity score' crash at ranking.",
                    "error",
                )
                continue
            minority = min(n_pos, n_neg)
            if minority < 5:
                msg(
                    f"⚠️ '{display_name}': severe class imbalance (minority class = {minority} of "
                    f"{n_total}). The resulting model will be unreliable.",
                    "error",
                )
            elif minority < 10:
                msg(
                    f"ℹ️ '{display_name}': small minority class ({minority} of {n_total}) — "
                    "consider collecting more data for this class.",
                    "info",
                )
            valid_tasks.append((task_key, label_col, display_name))
            label_valid &= y_num.notna() & y_num.isin([0, 1])

        tasks_to_train = valid_tasks
        if not tasks_to_train:
            msg("No valid tasks to train after data validation. Fix the issues above and try again.", "error")
            _write_job(job_id, sess_dir=sess_dir, status="error", stage="No valid tasks", messages=list(messages))
            return

        # Drop rows with missing/invalid labels for any selected task BEFORE
        # training, keeping df / feats / scaffold groups aligned. In append mode
        # each task keeps its own rows (old records lack the other label), so
        # filtering happens per task inside the training loop instead.
        if (not append_mode) and not bool(label_valid.all()):
            n_dropped = int((~label_valid).sum())
            msg(
                f"Dropped {n_dropped} row(s) with missing or invalid labels "
                f"({len(df) - n_dropped} remaining).",
                "error",
            )
            mask = label_valid.to_numpy()
            df = df[mask].reset_index(drop=True)
            feats = feats[mask].reset_index(drop=True)
            if scaffold_groups is not None:
                scaffold_groups = scaffold_groups[mask].reset_index(drop=True)

        # Canonical SMILES aligned with the FINAL frame (after any row drops) —
        # used to write the training-data manifests after each task is trained.
        canon_final = [canonicalize_smiles(s) for s in df[smiles_col].tolist()]

        all_metrics = {}
        all_graphs = {}
        all_best_params = {}
        all_robustness = {}
        robustness_files = {}
        export_files = {}
        combined_task_names = []
        overwritten = False

        for task_key, label_col, display_name in tasks_to_train:
            msg(f"Training {display_name} model…" + (" (hyper-parameter tuning)" if tune else ""))
            # Reuse the in-memory frame: no need to re-read features.csv and
            # clean it a second time for each task.
            X, y = split_features_and_label(feats, label_col)
            # In append mode old records may lack this task's label; keep only
            # rows usable for the task being trained and align scaffold groups.
            task_ok = y.notna()
            if not bool(task_ok.all()):
                X = X[task_ok]
                y = y[task_ok]
                groups_task = (
                    scaffold_groups.loc[X.index] if scaffold_groups is not None else None
                )
            else:
                groups_task = scaffold_groups

            model, best_params, splits = train_random_forest(
                X, y, random_state=42, tune=tune,
                groups=groups_task, task=task_key,
            )
            X_train, X_test, y_train, y_test = splits

            eval_dir = sess_dir / f"eval_{task_key}"
            eval_dir.mkdir(exist_ok=True)
            metrics = evaluate_model(
                model, X_train, X_test, y_train, y_test,
                task_name=task_key.title(), output_dir=str(eval_dir),
            )
            all_metrics[task_key] = metrics

            y_test_pred = model.predict(X_test)
            y_test_proba = model.predict_proba(X_test)[:, 1]

            # Students' ver3.1 calibration guard: if calibration squeezes every
            # test score below 0.5 while the raw forest does not, the decision
            # layer is effectively disabled. Stop instead of saving a silent
            # broken model.
            raw_test_proba = calibrated_estimator(model).predict_proba(X_test)[:, 1]
            if raw_test_proba.max() >= 0.5 > y_test_proba.max():
                raise ValueError(
                    f"{task_key} calibration compressed every test score below 0.5 "
                    f"(calibrated max {y_test_proba.max():.3f} vs raw forest max "
                    f"{raw_test_proba.max():.3f}). Change the calibration method."
                )

            # ── Optional robustness checks (students' notebook ver3.1) ──
            if run_robustness:
                rf_params = {
                    k: v for k, v in calibrated_estimator(model).get_params().items()
                    if k in (
                        "n_estimators", "max_depth", "min_samples_split",
                        "min_samples_leaf", "max_features", "max_samples",
                        "class_weight", "bootstrap", "criterion",
                    )
                }
                rob_dir = sess_dir / "robustness"
                rob_dir.mkdir(exist_ok=True)
                n_scr = int(os.environ.get("CRABLOX_Y_SCRAMBLES", "20"))
                n_perm = int(os.environ.get("CRABLOX_PERMUTATIONS", "200"))
                n_boot = int(os.environ.get("CRABLOX_BOOTSTRAPS", "500"))
                n_rep = int(os.environ.get("CRABLOX_REPEATS", "20"))
                msg(f"Running robustness checks for '{task_key}'…")

                rob = {
                    "y_scrambling": robustness_mod.y_scrambling(
                        X_train, y_train, X_test, y_test, rf_params, n=n_scr
                    ),
                    "permutation": robustness_mod.permutation_test(
                        X_train, y_train, X_test, y_test, rf_params, n=n_perm
                    ),
                    "bootstrap_ci": robustness_mod.bootstrap_ci(
                        y_test, y_test_proba, n=n_boot
                    ),
                    "repeated": None,
                    "leak_free_threshold": None,
                }
                if task_key == "activity" and groups_task is not None:
                    groups_train = groups_task.loc[X_train.index]
                    rob["repeated"] = robustness_mod.repeated_grouped_evaluation(
                        X_train, y_train, groups_train, rf_params, n=n_rep
                    )
                    rob["leak_free_threshold"] = robustness_mod.leak_free_f2_threshold(
                        X_train, y_train, groups_train, rf_params, method="isotonic"
                    )

                # Raw arrays go to CSV/JSON files; the job page gets summaries.
                pd.DataFrame({
                    "scrambled_mcc": rob["y_scrambling"]["scrambled_mcc"]
                }).to_csv(rob_dir / f"{task_key}_yscrambling.csv", index=False)
                pd.DataFrame({
                    "permuted_mcc": rob["permutation"]["permuted_mcc"]
                }).to_csv(rob_dir / f"{task_key}_permutation.csv", index=False)
                if rob["repeated"]:
                    pd.DataFrame(rob["repeated"]["rows"]).to_csv(
                        rob_dir / f"{task_key}_repeated_eval.csv", index=False
                    )

                rob_result = {
                    "y_scrambling": {
                        k: v for k, v in rob["y_scrambling"].items()
                        if k != "scrambled_mcc"
                    },
                    "permutation": {
                        k: v for k, v in rob["permutation"].items()
                        if k != "permuted_mcc"
                    },
                    "bootstrap_ci": rob["bootstrap_ci"],
                    "repeated": rob["repeated"],
                    "leak_free_threshold": rob["leak_free_threshold"],
                }
                all_robustness[task_key] = rob_result
                robustness_files[task_key] = f"robustness_{task_key}.json"
                (rob_dir / robustness_files[task_key]).write_text(
                    json.dumps(rob_result, indent=2, default=_json_default)
                )
                msg(
                    f"Robustness ({task_key}): Y-scramble "
                    f"{'PASS' if rob['y_scrambling']['pass'] else 'FAIL'} "
                    f"(real {rob['y_scrambling']['real_mcc']:.3f} vs max scrambled "
                    f"{rob['y_scrambling']['scrambled_max']}); permutation p="
                    f"{rob['permutation']['p_value']}."
                )

            test_ids = (
                df.loc[X_test.index, "Compound_ID"].values
                if "Compound_ID" in df.columns
                else [f"row_{i}" for i in X_test.index]
            )
            test_smiles = (
                df.loc[X_test.index, smiles_col].values
                if smiles_col in df.columns
                else [""] * len(X_test)
            )
            pd.DataFrame({
                "Compound_ID": test_ids,
                "Smiles": test_smiles,
                "True_Label": y_test.values,
                "Predicted_Label": y_test_pred,
                "Predicted_Proba": y_test_proba.round(4),
            }).to_csv(sess_dir / f"{task_key}_test_predictions.csv", index=False)
            pd.DataFrame([dict(metrics["test"])]).to_csv(
                sess_dir / f"{task_key}_test_metrics.csv", index=False
            )
            export_files[task_key] = {
                "predictions": f"{task_key}_test_predictions.csv",
                "metrics": f"{task_key}_test_metrics.csv",
            }

            # Keep a custom task name exactly as typed (don't .title() it,
            # which mangles names like "MyTestTask" -> "Mytesttask").
            label = task_key.title() if display_name in ("activity", "toxicity") else display_name.strip()
            combined_task_names.append(label)

            from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
            y_test_proba = model.predict_proba(X_test)[:, 1]
            y_train_proba = model.predict_proba(X_train)[:, 1]
            fpr_tr, tpr_tr, _ = roc_curve(y_train, y_train_proba)
            fpr_te, tpr_te, _ = roc_curve(y_test, y_test_proba)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr_tr, tpr_tr, label=f"Train AUC={roc_auc_score(y_train, y_train_proba):.3f}")
            ax.plot(fpr_te, tpr_te, label=f"Test AUC={roc_auc_score(y_test, y_test_proba):.3f}")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
            ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
            ax.set_title(f"ROC — {task_key.title()}")
            ax.legend(fontsize=9); fig.tight_layout()
            all_graphs[f"roc_{task_key}"] = fig_to_b64(fig); plt.close(fig)

            cm = confusion_matrix(y_test, model.predict(X_test))
            fig, ax = plt.subplots(figsize=(4, 3.5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            ax.set_title(f"CM — {task_key.title()}")
            fig.tight_layout()
            all_graphs[f"cm_{task_key}"] = fig_to_b64(fig); plt.close(fig)

            importances = calibrated_estimator(model).feature_importances_
            idx = np.argsort(importances)[::-1][:15]
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.barh(range(len(idx)), importances[idx][::-1], align="center", color="steelblue")
            ax.set_yticks(range(len(idx)))
            ax.set_yticklabels([X.columns[i] for i in idx[::-1]], fontsize=8)
            ax.set_xlabel("Importance")
            ax.set_title(f"Top 15 Features — {task_key.title()}")
            fig.tight_layout()
            all_graphs[f"importance_{task_key}"] = fig_to_b64(fig); plt.close(fig)

            topo_indices = ["Wiener", "Zagreb1", "Zagreb2", "Balaban_RDKit"]
            topo_imps = {}
            for feat_name in topo_indices:
                if feat_name in X.columns:
                    col_idx = list(X.columns).index(feat_name)
                    topo_imps[feat_name] = importances[col_idx]
            if topo_imps:
                fig, ax = plt.subplots(figsize=(5, 3.5))
                labels = list(topo_imps.keys())
                values = list(topo_imps.values())
                colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
                bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1])
                ax.set_xlabel("Importance")
                ax.set_title(f"Topological Indices — {task_key.title()}")
                for bar, val in zip(bars, values[::-1]):
                    ax.text(bar.get_width() + 0.0003, bar.get_y() + bar.get_height()/2,
                            f"{val:.4f}", va="center", fontsize=9)
                fig.tight_layout()
                all_graphs[f"topo_{task_key}"] = fig_to_b64(fig)
                all_graphs[f"topo_data_{task_key}"] = {k: round(v, 6) for k, v in topo_imps.items()}
                plt.close(fig)

            model_path = sess_dir / f"{task_key}_model.pkl"
            save_model_with_metadata(model, str(model_path), descriptor_cols, impute_medians)
            shared_path = app.config["MODEL_FOLDER"] / f"{task_key}_{model_name}.pkl"
            if shared_path.exists():
                overwritten = True
            save_model_with_metadata(model, str(shared_path), descriptor_cols, impute_medians)
            save_model_owner(model_name, username)

            # Persist exactly what this model trained on so future uploads can
            # be checked for duplicates (append mode).
            internal_label = "Activity_Label" if task_key == "activity" else "Toxicity_Label"
            external_label = (
                external_act_label if task_key == "activity" else external_tox_label
            )
            manifest_records = build_training_records(
                df, smiles_col, internal_label, canon_final
            )
            try:
                save_training_manifest(task_key, model_name, external_label, manifest_records)
                msg(
                    f"Stored {len(manifest_records):,} training compound(s) for "
                    f"'{task_key}' append tracking.",
                    "info",
                )
            except Exception as e:
                msg(f"⚠️ Could not save the training manifest for '{task_key}': {e}", "error")

            if tune and best_params:
                all_best_params[task_key] = best_params

        msg("Training complete — rendering results…")
        preview_cols = [c for c in df.columns if c not in ("mol",)]
        dataset_preview = df[preview_cols].head(10).to_dict(orient="records")
        dataset_columns = list(preview_cols)

        result_ctx = dict(
            # Lookup keys MUST be the task ids ('activity'/'toxicity') because
            # metrics/graphs/exports are keyed that way; display labels are
            # passed separately so custom task names still show in headings.
            tasks=[task_key for task_key, _, _ in tasks_to_train],
            task_labels=combined_task_names,
            all_metrics=all_metrics,
            all_graphs=all_graphs,
            all_best_params=all_best_params if tune else None,
            n_samples=len(df),
            n_features=len(descriptor_cols),
            tune=tune,
            model_name=model_name,
            dataset_preview=dataset_preview,
            dataset_columns=dataset_columns,
            overwritten=overwritten,
            export_files=export_files,
            append_notes=append_notes,
            append=append_mode,
            all_robustness=all_robustness,
            robustness_files=robustness_files,
        )
        # session_id is filled at render time from the polling request's cookie
        _write_job(
            job_id,
            sess_dir=sess_dir,
            status="done",
            stage="Done",
            messages=list(messages),
            result=_coerce_context(result_ctx),
        )

    except KeyError as e:
        msg(f"Missing column: {e}. Make sure your CSV has the required label column(s).", "error")
        _write_job(job_id, sess_dir=sess_dir, status="error", stage="Error", messages=list(messages))
    except ValueError as e:
        msg(f"Data error: {e}", "error")
        _write_job(job_id, sess_dir=sess_dir, status="error", stage="Error", messages=list(messages))
    except Exception as e:
        import traceback
        traceback.print_exc()
        msg(f"Unexpected error: {e}", "error")
        _write_job(job_id, sess_dir=sess_dir, status="error", stage="Error", messages=list(messages))
    finally:
        stop_heartbeat.set()


@app.route("/train/status/<job_id>")
@login_required
def train_status(job_id):
    """Live status page that polls /train/job/<job_id> via JS."""
    job = _read_job(job_id)
    if job.get("status") == "missing":
        flash("Unknown training job.", "error")
        return redirect(url_for("train"))
    return render_template("train_status.html", job_id=job_id)


HEARTBEAT_TIMEOUT = 180  # seconds without a heartbeat ⇒ owner worker is gone


@app.route("/train/job/<job_id>")
@login_required
def train_job_status(job_id):
    """JSON endpoint polled by the status page."""
    job = _read_job(job_id)
    if job.get("status") == "running":
        heartbeat = job.get("heartbeat")
        try:
            stale = heartbeat is None or (time.time() - float(heartbeat)) > HEARTBEAT_TIMEOUT
        except (TypeError, ValueError):
            stale = True
        if stale:
            messages = list(job.get("messages") or [])
            messages.append({
                "level": "error",
                "text": "Training was interrupted because the server worker "
                        "stopped (restart, deploy, or out-of-memory). Please "
                        "start the training again.",
            })
            _write_job(job_id, status="error", stage="Interrupted", messages=messages)
            job = _read_job(job_id)
    return jsonify(job)


@app.route("/train/result/<job_id>")
@login_required
def train_result(job_id):
    """Render the finished training results (reuses train_result.html)."""
    job = _read_job(job_id)
    if job.get("status") != "done" or not job.get("result"):
        return redirect(url_for("train_status", job_id=job_id))
    ctx = dict(job["result"])
    ctx["session_id"] = session.get("session_id")
    return render_template("train_result.html", **ctx)


# ── PREDICT ROUTE ───────────────────────────────────────────────────────────

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    """
    GET:  Show the prediction upload form.
    POST: Process uploaded CSV, run predictions, show results.
    """
    if request.method == "GET":
        available_models = list_available_models()
        return render_template("predict.html",
                              available_models=available_models)

    # ── POST: handle upload ──
    file = request.files.get("dataset")
    if not file or file.filename == "":
        flash("Please select a file to upload.", "error")
        return redirect(url_for("predict"))

    if not allowed_file(file.filename):
        flash("Only CSV and Excel (.xlsx) files are allowed.", "error")
        return redirect(url_for("predict"))

    predict_activity = request.form.get("predict_activity") == "on"
    predict_toxicity = request.form.get("predict_toxicity") == "on"

    if not predict_activity and not predict_toxicity:
        flash("Select at least one prediction task.", "error")
        return redirect(url_for("predict"))

    sess_dir = get_session_dir()
    filename = secure_filename(file.filename)
    upload_path = sess_dir / filename
    file.save(str(upload_path))

    try:
        import joblib

        # Load data
        df = pd.read_csv(upload_path) if upload_path.suffix.lower() == ".csv" else pd.read_excel(upload_path)

        # Check for SMILES column → extract features
        try:
            smiles_col = parse_smiles_column(df)
        except ValueError:
            smiles_col = None

        # ── Duplicate detection for prediction ──
        if smiles_col:
            df, dup_count = dedup_by_canonical_smiles(df, smiles_col)
            if dup_count:
                flash(
                    f"ℹ️ Found {dup_count} duplicate SMILES in prediction data (structure-based) — kept first occurrence.",
                    "info"
                )

        mol_list = []  # empty for pre-computed-feature uploads (no RDKit path)
        if smiles_col:
            mol_list = create_molecules(df[smiles_col])
            failed_count = sum(1 for m in mol_list if m is None)
            if failed_count:
                flash(
                    f"⚠️ {failed_count} of {len(mol_list)} SMILES failed to parse and were dropped. "
                    "Check your CSV for invalid SMILES strings.",
                    "error"
                )
            valid_mask = [m is not None for m in mol_list]
            if not all(valid_mask):
                df = df[valid_mask].reset_index(drop=True)
                mol_list = [m for m in mol_list if m is not None]

            desc_df = compute_all_rdkit_descriptors(mol_list)
            topo_df = compute_topological_indices(mol_list)
            X = pd.concat([desc_df, topo_df], axis=1)
        else:
            # Assume pre-computed features
            drop_cols = {"Compound_ID", "Name", "Smiles", "mol", "Activity_Label", "Toxicity_Label"}
            X = df.drop(columns=list(drop_cols & set(df.columns)), errors="ignore")
            X = X.select_dtypes(include=[np.number])

        results = df.copy()
        graphs = {}

        # Get selected model name
        selected_model = request.form.get("model_name", "default").strip()
        if not selected_model:
            selected_model = "default"

        # Train/screen overlap guard (students' notebook ver3): compounds that
        # were used to train the selected model are recall, not prediction.
        model_dir = app.config["MODEL_FOLDER"]
        guard_tasks = []
        if predict_activity and (
            (model_dir / f"activity_{selected_model}.pkl").exists()
            or (model_dir / "activity.pkl").exists()
        ):
            guard_tasks.append("activity")
        if predict_toxicity and (
            (model_dir / f"toxicity_{selected_model}.pkl").exists()
            or (model_dir / "toxicity.pkl").exists()
        ):
            guard_tasks.append("toxicity")
        if smiles_col and guard_tasks:
            warn_missing_overlap_manifests(guard_tasks, selected_model)
            overlaps = find_train_screen_overlap(df, smiles_col, selected_model, guard_tasks)
            if overlaps:
                parts = []
                for task, ids in overlaps:
                    shown = ", ".join(str(x) for x in ids[:8])
                    if len(ids) > 8:
                        shown += f" (+{len(ids) - 8} more)"
                    parts.append(f"{task}: {shown}")
                raise ValueError(
                    "Some uploaded compounds are identical to compounds used to train "
                    "the selected model(s). These are recall, not prediction — remove "
                    "them from the upload or retrain after excluding them. Overlaps: "
                    + "; ".join(parts)
                )

        # Applicability-domain columns (students' notebook ver3, AD-lite).
        if smiles_col:
            ad_task = None
            if predict_activity and (
                (model_dir / f"activity_{selected_model}.pkl").exists()
                or (model_dir / "activity.pkl").exists()
            ):
                ad_task = "activity"
            elif predict_toxicity and (
                (model_dir / f"toxicity_{selected_model}.pkl").exists()
                or (model_dir / "toxicity.pkl").exists()
            ):
                ad_task = "toxicity"
            if ad_task:
                try:
                    ad_cols = applicability_columns(df, smiles_col, ad_task, selected_model)
                except Exception as e:
                    ad_cols = None
                    flash(f"⚠️ Applicability-domain check failed: {e}", "error")
                if ad_cols:
                    for col, vals in ad_cols.items():
                        results[col] = vals
                    n_in = int(ad_cols["In_Applicability_Domain"].sum())
                    flash(
                        f"ℹ️ Applicability domain ({ad_task} training): {n_in}/{len(df)} "
                        "compounds in domain (Tanimoto ≥ 0.30).",
                        "info",
                    )

        # Activity prediction
        if predict_activity:
            act_path = app.config["MODEL_FOLDER"] / f"activity_{selected_model}.pkl"
            if not act_path.exists():
                # Fallback: try old naming
                act_path = app.config["MODEL_FOLDER"] / "activity.pkl"
            if act_path.exists():
                act_model = joblib.load(act_path)
                X_aligned = align_features_for_model(X, act_model)
                results["Activity_Prediction"] = act_model.predict(X_aligned)
                try:
                    results["Activity_Score"] = act_model.predict_proba(X_aligned)[:, 1].round(4)
                except Exception:
                    pass

                # Distribution pie chart
                fig, ax = plt.subplots(figsize=(4, 4))
                counts = results["Activity_Prediction"].value_counts()
                # Explicit class order so colors always match the label.
                vals = [int(counts.get(1, 0)), int(counts.get(0, 0))]
                labels = [f"Active ({vals[0]})", f"Inactive ({vals[1]})"]
                ax.pie(vals, labels=labels, autopct="%1.1f%%",
                       colors=["#2ecc71", "#e74c3c"], startangle=90)
                ax.set_title("Activity Predictions")
                fig.tight_layout()
                graphs["activity_pie"] = fig_to_b64(fig); plt.close(fig)

        # Toxicity prediction
        if predict_toxicity:
            tox_path = app.config["MODEL_FOLDER"] / f"toxicity_{selected_model}.pkl"
            if not tox_path.exists():
                tox_path = app.config["MODEL_FOLDER"] / "toxicity.pkl"
            if tox_path.exists():
                tox_model = joblib.load(tox_path)
                X_aligned = align_features_for_model(X, tox_model)
                results["Toxicity_Prediction"] = tox_model.predict(X_aligned)
                try:
                    results["Toxicity_Score"] = tox_model.predict_proba(X_aligned)[:, 1].round(4)
                except Exception:
                    pass

                fig, ax = plt.subplots(figsize=(4, 4))
                counts = results["Toxicity_Prediction"].value_counts()
                # Explicit class order so colors always match the label.
                vals = [int(counts.get(1, 0)), int(counts.get(0, 0))]
                labels = [f"Toxic ({vals[0]})", f"Safe ({vals[1]})"]
                ax.pie(vals, labels=labels, autopct="%1.1f%%",
                       colors=["#e74c3c", "#2ecc71"], startangle=90)
                ax.set_title("Toxicity Predictions")
                fig.tight_layout()
                graphs["toxicity_pie"] = fig_to_b64(fig); plt.close(fig)

        # ── Add human-readable labels and chemical class ──
        if "Activity_Prediction" in results.columns:
            results["Activity_Label_Text"] = results["Activity_Prediction"].map(
                {1: "Active (inhibits OXA-23)", 0: "Inactive"}
            )
        if "Toxicity_Prediction" in results.columns:
            results["Toxicity_Label_Text"] = results["Toxicity_Prediction"].map(
                {1: "Toxic to humans", 0: "Safe"}
            )
        if mol_list:
            results["Chemical_Class"] = [classify_compound(m) for m in mol_list]
        else:
            # Pre-computed-feature upload: no RDKit molecules available.
            results["Chemical_Class"] = "Unknown"

        # ── Generate molecule structure images (up to 50) ──
        mol_images = []
        if smiles_col and mol_list:
            for i, mol in enumerate(mol_list[:50]):
                img_b64 = mol_to_b64(mol)
                if img_b64:
                    compound_id = str(df.iloc[i].get("Compound_ID", f"Cmp {i+1}"))
                    mol_images.append({"id": compound_id, "image": img_b64})
        graphs["mol_images"] = mol_images
        graphs["total_molecules"] = len(mol_list)

        # Save results
        result_path = sess_dir / "predictions.csv"
        results.to_csv(result_path, index=False)

        # ── Build prediction summary for AI explainer ──
        prediction_summary = {
            "task": [],
            "total_compounds": len(results),
            "activity_counts": {},
            "toxicity_counts": {},
            "top_features": [],
        }
        if predict_activity:
            prediction_summary["task"].append("activity")
            act_counts = results.get("Activity_Prediction", pd.Series()).value_counts().to_dict()
            prediction_summary["activity_counts"] = {
                "active": int(act_counts.get(1, 0)),
                "inactive": int(act_counts.get(0, 0)),
            }
        if predict_toxicity:
            prediction_summary["task"].append("toxicity")
            tox_counts = results.get("Toxicity_Prediction", pd.Series()).value_counts().to_dict()
            prediction_summary["toxicity_counts"] = {
                "toxic": int(tox_counts.get(1, 0)),
                "safe": int(tox_counts.get(0, 0)),
            }
        prediction_summary["task"] = " and ".join(prediction_summary["task"]) or "activity and toxicity"

        # Get top features from the activity model if available
        if predict_activity:
            act_path = app.config["MODEL_FOLDER"] / f"activity_{selected_model}.pkl"
            if not act_path.exists():
                act_path = app.config["MODEL_FOLDER"] / "activity.pkl"
            if act_path.exists():
                act_model = joblib.load(act_path)
                try:
                    feature_names = getattr(act_model, "_descriptor_cols", None) or act_model.feature_names_in_
                    importances = calibrated_estimator(act_model).feature_importances_
                    top_idx = np.argsort(importances)[::-1][:5]
                    prediction_summary["top_features"] = [
                        {"feature": str(feature_names[i]), "importance": round(float(importances[i]), 4)}
                        for i in top_idx
                    ]
                except Exception:
                    pass

        # Store in session as JSON for the /explain endpoint
        import json as _json
        session["prediction_summary"] = _json.dumps(prediction_summary)

        # Preview table (first 20 rows)
        # Preview table — show all result columns
        preview_cols = [c for c in results.columns if c not in ("mol",)]
        preview = results[preview_cols].head(20).to_dict(orient="records")
        columns = list(results[preview_cols].columns)

        return render_template(
            "predict_result.html",
            graphs=graphs,
            preview=preview,
            columns=columns,
            total_rows=len(results),
            result_filename=result_path.name,
            session_id=session.get("session_id"),
            ai_available=ai_is_available(),
        )

    except Exception as e:
        flash(f"Error during prediction: {e}", "error")
        return redirect(url_for("predict"))


# ── PLANT PREDICT ROUTE ────────────────────────────────────────────────────

@app.route("/plant", methods=["GET", "POST"])
@login_required
def plant():
    """
    GET:  Show the plant upload form (photo + name).
    POST: Look up the plant's compounds in the built-in database, predict activity & toxicity.
    """
    if request.method == "GET":
        available_models = list_available_models()
        has_models = len(available_models) > 0
        return render_template("plant.html", has_models=has_models,
                              available_models=available_models)

    plant_name = request.form.get("plant_name", "").strip()
    if not plant_name:
        flash("Please enter a plant name.", "error")
        return redirect(url_for("plant"))

    # Save uploaded photo (optional)
    photo_b64 = None
    photo_mime = None
    photo_file = request.files.get("plant_photo")
    if photo_file and photo_file.filename:
        import base64 as _b64
        photo_bytes = photo_file.read()
        photo_b64 = _b64.b64encode(photo_bytes).decode("utf-8")
        photo_mime = sniff_image_mime(photo_bytes, getattr(photo_file, "mimetype", None))

    sess_dir = get_session_dir()

    try:
        import joblib

        # Built-in (offline) plant-compound lookup
        compounds = search_plant_compounds(plant_name)
        if not compounds:
            # Try alternative search
            compounds = search_by_species_and_activity(plant_name)

        if not compounds:
            flash(
                f"No compounds found for '{plant_name}' in the built-in plant database. "
                "Try a different plant name (scientific name works best, e.g. 'Artemisia annua').",
                "error"
            )
            return redirect(url_for("plant"))

        # Convert to DataFrame and extract features
        import pandas as pd
        df = pd.DataFrame(compounds)
        smiles_list = df["smiles"].tolist()

        from extract_features import create_molecules, compute_all_rdkit_descriptors, compute_topological_indices
        mol_list = create_molecules(pd.Series(smiles_list))
        failed_count = sum(1 for m in mol_list if m is None)
        if failed_count:
            flash(
                f"⚠️ {failed_count} of {len(mol_list)} SMILES failed to parse and were dropped.",
                "error"
            )
        valid = [m is not None for m in mol_list]
        df = df[valid].reset_index(drop=True)
        mol_list = [m for m in mol_list if m is not None]

        if not mol_list:
            flash("None of the compounds could be parsed. Try a different plant.", "error")
            return redirect(url_for("plant"))

        desc_df = compute_all_rdkit_descriptors(mol_list)
        topo_df = compute_topological_indices(mol_list)
        X = pd.concat([desc_df, topo_df], axis=1)

        results = df.copy()
        graphs = {}

        # Generate molecule images (up to 50)
        mol_images = []
        for i, mol in enumerate(mol_list[:50]):
            img_b64 = mol_to_b64(mol)
            if img_b64:
                mol_images.append({
                    "id": df.iloc[i].get("name", f"Cmp {i+1}"),
                    "image": img_b64,
                })
        graphs["total_molecules"] = len(mol_list)
        graphs["mol_images"] = mol_images

        # Get selected model name
        selected_model = request.form.get("model_name", "default").strip()
        if not selected_model:
            selected_model = "default"

        # Activity prediction
        act_path = app.config["MODEL_FOLDER"] / f"activity_{selected_model}.pkl"
        if not act_path.exists():
            act_path = app.config["MODEL_FOLDER"] / "activity.pkl"
        if act_path.exists():
            act_model = joblib.load(act_path)
            X_aligned = align_features_for_model(X, act_model)
            results["Activity_Prediction"] = act_model.predict(X_aligned)
            try:
                results["Activity_Score"] = act_model.predict_proba(X_aligned)[:, 1].round(4)
            except Exception:
                pass

        # Toxicity prediction
        tox_path = app.config["MODEL_FOLDER"] / f"toxicity_{selected_model}.pkl"
        if not tox_path.exists():
            tox_path = app.config["MODEL_FOLDER"] / "toxicity.pkl"
        if tox_path.exists():
            tox_model = joblib.load(tox_path)
            X_aligned = align_features_for_model(X, tox_model)
            results["Toxicity_Prediction"] = tox_model.predict(X_aligned)
            try:
                results["Toxicity_Score"] = tox_model.predict_proba(X_aligned)[:, 1].round(4)
            except Exception:
                pass

        # ── Add human-readable labels and chemical class ──
        if "Activity_Prediction" in results.columns:
            results["Activity_Label_Text"] = results["Activity_Prediction"].map(
                {1: "Active (inhibits OXA-23)", 0: "Inactive"}
            )
        if "Toxicity_Prediction" in results.columns:
            results["Toxicity_Label_Text"] = results["Toxicity_Prediction"].map(
                {1: "Toxic to humans", 0: "Safe"}
            )
        results["Chemical_Class"] = [classify_compound(m) for m in mol_list]

        # Build preview
        preview_cols = ["name", "smiles", "formula", "Chemical_Class"]
        for col in ["Activity_Prediction", "Activity_Score", "Toxicity_Prediction", "Toxicity_Score"]:
            if col in results.columns:
                preview_cols.append(col)

        preview = results[preview_cols].to_dict(orient="records")
        columns = list(preview_cols)

        # Build AI context
        prediction_summary = {
            "task": "plant compound activity and toxicity",
            "total_compounds": len(results),
            "activity_counts": {},
            "toxicity_counts": {},
            "top_features": [],
        }
        if "Activity_Prediction" in results.columns:
            act_counts = results["Activity_Prediction"].value_counts().to_dict()
            prediction_summary["activity_counts"] = {
                "active": int(act_counts.get(1, 0)),
                "inactive": int(act_counts.get(0, 0)),
            }
        if "Toxicity_Prediction" in results.columns:
            tox_counts = results["Toxicity_Prediction"].value_counts().to_dict()
            prediction_summary["toxicity_counts"] = {
                "toxic": int(tox_counts.get(1, 0)),
                "safe": int(tox_counts.get(0, 0)),
            }

        import json as _json
        session["prediction_summary"] = _json.dumps(prediction_summary)

        # Save results
        result_path = sess_dir / "plant_predictions.csv"
        results.to_csv(result_path, index=False)

        return render_template(
            "plant_result.html",
            plant_name=plant_name,
            photo_b64=photo_b64,
            photo_mime=photo_mime,
            compounds_found=len(results),
            graphs=graphs,
            preview=preview,
            columns=columns,
            result_filename=result_path.name,
            session_id=session.get("session_id"),
            ai_available=ai_is_available(),
        )

    except Exception as e:
        flash(f"Error: {e}", "error")
        return redirect(url_for("plant"))


# ── RANKING ROUTE — Top Compounds ─────────────────────────────────────────

@app.route("/ranking", methods=["GET", "POST"])
@login_required
def ranking():
    """
    GET:  Show ranking upload form.
    POST: Predict all compounds, sort by combined score, show top 10.
    """
    if request.method == "GET":
        available_models = list_available_models()
        return render_template("ranking.html", available_models=available_models)

    files = request.files.getlist("datasets")
    valid_files = [f for f in files if f.filename and allowed_file(f.filename)]
    if not valid_files:
        flash("Please select at least one CSV or Excel file to upload.", "error")
        return redirect(url_for("ranking"))

    sess_dir = get_session_dir()

    try:
        import joblib

        # Merge all uploaded CSVs with source tracking
        all_dfs = []
        for f in valid_files:
            fname = secure_filename(f.filename)
            upload_path = sess_dir / fname
            f.save(str(upload_path))
            df_part = pd.read_csv(upload_path) if upload_path.suffix.lower() == ".csv" else pd.read_excel(upload_path)
            try:
                smi_col = parse_smiles_column(df_part)
            except ValueError:
                flash(f"File '{f.filename}' has no SMILES column. Skipped.", "error")
                continue
            df_part["Source_File"] = f.filename  # track origin
            all_dfs.append(df_part)

        if not all_dfs:
            flash("No valid files with SMILES columns found.", "error")
            return redirect(url_for("ranking"))

        df = pd.concat(all_dfs, ignore_index=True)
        n_before = len(df)

        MAX_RANKING_COMPOUNDS = 5000
        if n_before > MAX_RANKING_COMPOUNDS:
            flash(
                f"Dataset too large for ranking: {n_before:,} compounds "
                f"(max {MAX_RANKING_COMPOUNDS:,}). "
                f"Reduce your input or enable deduplication.",
                "error",
            )
            return redirect(url_for("ranking"))

        # Check if user wants deduplication (default: True)
        deduplicate = request.form.get("deduplicate", "on") == "on"

        # Deduplicate: keep first occurrence of each SMILES (if enabled)
        try:
            smiles_col = parse_smiles_column(df)
        except ValueError:
            flash("Could not find SMILES column in merged data.", "error")
            return redirect(url_for("ranking"))

        if deduplicate:
            dupes = df[smiles_col].duplicated()
            raw_dup_count = dupes.sum()
            df, dup_count = dedup_by_canonical_smiles(df, smiles_col)
            if dup_count:
                df = df.drop_duplicates(subset=[smiles_col], keep="first").reset_index(drop=True)
                flash(f"ℹ️ Merged {len(valid_files)} files ({n_before} compounds). Removed {dup_count} duplicate SMILES (structure-based) — kept first occurrence.", "info")
            else:
                flash(f"ℹ️ Merged {len(valid_files)} files: {n_before} total compounds, no duplicates found.", "info")
        else:
            flash(f"ℹ️ Merged {len(valid_files)} files: {n_before} total compounds (duplicates kept).", "info")

        try:
            smiles_col = parse_smiles_column(df)
        except ValueError:
            smiles_col = None

        if not smiles_col:
            flash("Could not find a SMILES column in your file.", "error")
            return redirect(url_for("ranking"))

        mol_list = create_molecules(df[smiles_col])
        failed = sum(1 for m in mol_list if m is None)
        if failed:
            flash(f"⚠️ {failed} SMILES failed to parse and were dropped.", "error")
        valid = [m is not None for m in mol_list]
        if not all(valid):
            df = df[valid].reset_index(drop=True)
            mol_list = [m for m in mol_list if m is not None]

        desc_df = compute_all_rdkit_descriptors(mol_list)
        topo_df = compute_topological_indices(mol_list)
        X = pd.concat([desc_df, topo_df], axis=1)
        results = pd.concat([df.copy(), topo_df.reset_index(drop=True)], axis=1)

        selected_model = request.form.get("model_name", "default").strip() or "default"
        tasks_found = []

        # Train/screen overlap guard (students' notebook ver3): identical parent
        # structures from the training set would dominate the ranking.
        model_dir = app.config["MODEL_FOLDER"]
        guard_tasks = []
        if (model_dir / f"activity_{selected_model}.pkl").exists() or (model_dir / "activity.pkl").exists():
            guard_tasks.append("activity")
        if (model_dir / f"toxicity_{selected_model}.pkl").exists() or (model_dir / "toxicity.pkl").exists():
            guard_tasks.append("toxicity")
        if smiles_col and guard_tasks:
            warn_missing_overlap_manifests(guard_tasks, selected_model)
            overlaps = find_train_screen_overlap(df, smiles_col, selected_model, guard_tasks)
            if overlaps:
                parts = []
                for task, ids in overlaps:
                    shown = ", ".join(str(x) for x in ids[:8])
                    if len(ids) > 8:
                        shown += f" (+{len(ids) - 8} more)"
                    parts.append(f"{task}: {shown}")
                raise ValueError(
                    "Some uploaded compounds are identical to compounds used to train "
                    "the selected model(s). These are recall, not prediction — remove "
                    "them from the upload or retrain after excluding them. Overlaps: "
                    + "; ".join(parts)
                )

        # Applicability-domain columns (students' notebook ver3, AD-lite).
        if smiles_col:
            ad_task = None
            if (model_dir / f"activity_{selected_model}.pkl").exists() or (model_dir / "activity.pkl").exists():
                ad_task = "activity"
            elif (model_dir / f"toxicity_{selected_model}.pkl").exists() or (model_dir / "toxicity.pkl").exists():
                ad_task = "toxicity"
            if ad_task:
                try:
                    ad_cols = applicability_columns(df, smiles_col, ad_task, selected_model)
                except Exception as e:
                    ad_cols = None
                    flash(f"⚠️ Applicability-domain check failed: {e}", "error")
                if ad_cols:
                    for col, vals in ad_cols.items():
                        results[col] = vals
                    n_in = int(ad_cols["In_Applicability_Domain"].sum())
                    flash(
                        f"ℹ️ Applicability domain ({ad_task} training): {n_in}/{len(df)} "
                        "compounds in domain (Tanimoto ≥ 0.30).",
                        "info",
                    )

        # Activity prediction
        act_path = app.config["MODEL_FOLDER"] / f"activity_{selected_model}.pkl"
        if not act_path.exists():
            act_path = app.config["MODEL_FOLDER"] / "activity.pkl"
        if act_path.exists():
            act_model = joblib.load(act_path)
            Xa = align_features_for_model(X, act_model)
            try:
                results["Activity_Prediction"] = act_model.predict(Xa)
            except Exception as e:
                flash(f"Activity model prediction failed: {e}", "error")
                return redirect(url_for("ranking"))
            try:
                act_proba = act_model.predict_proba(Xa)[:, 1]
                results["activity_score"] = act_proba              # full precision (notebook-style)
                results["Activity_Score"] = act_proba.round(4)    # rounded (UI/display)
            except Exception:
                # predict_proba can fail for single-class models; degrade to the
                # binary prediction so ranking still works instead of crashing.
                results["activity_score"] = results["Activity_Prediction"].astype(float)
                results["Activity_Score"] = results["activity_score"].round(4)
            tasks_found.append("activity")

        # Toxicity prediction
        tox_path = app.config["MODEL_FOLDER"] / f"toxicity_{selected_model}.pkl"
        if not tox_path.exists():
            tox_path = app.config["MODEL_FOLDER"] / "toxicity.pkl"
        if tox_path.exists():
            tox_model = joblib.load(tox_path)
            Xt = align_features_for_model(X, tox_model)
            try:
                results["Toxicity_Prediction"] = tox_model.predict(Xt)
            except Exception as e:
                flash(f"Toxicity model prediction failed: {e}", "error")
                return redirect(url_for("ranking"))
            try:
                tox_proba = tox_model.predict_proba(Xt)[:, 1]
                results["toxicity_score"] = tox_proba              # full precision (notebook-style)
                results["Toxicity_Score"] = tox_proba.round(4)    # rounded (UI/display)
            except Exception:
                # predict_proba can fail for single-class models; degrade to the
                # binary prediction so ranking still works instead of crashing.
                results["toxicity_score"] = results["Toxicity_Prediction"].astype(float)
                results["Toxicity_Score"] = results["toxicity_score"].round(4)
            tasks_found.append("toxicity")

        if not tasks_found:
            flash("No trained models found for the selected name.", "error")
            return redirect(url_for("ranking"))

        # ── Scoring formula (student-selectable) ──────────────────────────────
        formula = request.form.get("formula", "multiplicative").strip()
        w1_raw = float(request.form.get("weight_activity", 50)) / 100.0
        w2_raw = float(request.form.get("weight_safety", 50)) / 100.0
        w_sum = w1_raw + w2_raw
        w1 = w1_raw / w_sum if w_sum > 0 else 0.5
        w2 = w2_raw / w_sum if w_sum > 0 else 0.5

        has_act = "activity_score" in results.columns
        has_tox = "toxicity_score" in results.columns

        if has_act and has_tox:
            results["safety_score"] = 1.0 - results["toxicity_score"]               # full precision
            results["Safety_Score"] = results["safety_score"].round(4)            # rounded (UI)
            if formula == "subtractive":
                results["priority_score"] = results["activity_score"] - results["toxicity_score"]
            elif formula == "safety_weighted":
                tox_sq = (results["toxicity_score"] ** 2).clip(0, 1)
                results["priority_score"] = results["activity_score"] * (1.0 - tox_sq)
            elif formula == "weighted":
                results["priority_score"] = w1 * results["activity_score"] + w2 * results["safety_score"]
            else:  # multiplicative (default — matches notebook)
                results["priority_score"] = results["activity_score"] * results["safety_score"]
            results["Priority_Score"] = results["priority_score"].round(4)
            sort_col = "Priority_Score"
        elif has_act:
            results["priority_score"] = results["activity_score"]
            results["Priority_Score"] = results["Activity_Score"].round(4)
            sort_col = "Priority_Score"
        elif has_tox:
            results["safety_score"] = 1.0 - results["toxicity_score"]
            results["Safety_Score"] = results["safety_score"].round(4)
            results["priority_score"] = results["safety_score"]
            results["Priority_Score"] = results["Safety_Score"].round(4)
            sort_col = "Priority_Score"
        else:
            flash(
                "Could not compute activity/toxicity scores for the selected "
                "model(s). Re-train the model and try again.",
                "error",
            )
            return redirect(url_for("ranking"))

        # Formula label for results display
        formula_labels = {
            "multiplicative": "A × (1 − T)",
            "subtractive":    "A − T",
            "safety_weighted":"A × (1 − T²)",
            "weighted":       f"{w1:.2f} × A + {w2:.2f} × S",
        }
        formula_display = formula_labels.get(formula, formula_labels["multiplicative"])

        # Sort by priority score
        results = results.sort_values(sort_col, ascending=False).reset_index(drop=True)

        # Add Rank column + notebook-style binary predicted labels
        results.insert(0, "Rank", range(1, len(results) + 1))
        if "Activity_Score" in results.columns:
            results["Activity_Predicted_Label"] = (results["Activity_Score"] >= 0.5).astype(int)
        if "Toxicity_Score" in results.columns:
            results["Toxicity_Predicted_Label"] = (results["Toxicity_Score"] >= 0.5).astype(int)

        # Save results in notebook-style column order (flavonoid_top15_shortlist format)
        export_cols = [
            "Rank", "Compound_ID", smiles_col,
            "Wiener", "Zagreb1", "Zagreb2", "Balaban_RDKit",
            "activity_score", "Activity_Predicted_Label",
            "toxicity_score", "Toxicity_Predicted_Label",
            "safety_score", "priority_score",
        ]
        export_cols = [c for c in export_cols if c in results.columns]
        for c in ("Max_Train_Similarity", "In_Applicability_Domain", "Identical_to_Training"):
            if c in results.columns and c not in export_cols:
                export_cols.append(c)
        if "Source_File" in results.columns:
            export_cols.append("Source_File")
        result_path = sess_dir / "ranking.csv"
        results[export_cols].to_csv(result_path, index=False)
        top15_path = sess_dir / "ranking_top15.csv"
        results.head(15)[export_cols].to_csv(top15_path, index=False)

        # Take top 15 for display
        results_display = results.head(15).reset_index(drop=True)

        # Add chemical class and labels
        mol_list_ranked = create_molecules(pd.Series(results_display[smiles_col].tolist()))
        results_display["Chemical_Class"] = [classify_compound(m) for m in mol_list_ranked]
        if "Activity_Prediction" in results_display.columns:
            results_display["Activity_Label_Text"] = results_display["Activity_Prediction"].map(
                {1: "Active (inhibits OXA-23)", 0: "Inactive"})
        if "Toxicity_Prediction" in results_display.columns:
            results_display["Toxicity_Label_Text"] = results_display["Toxicity_Prediction"].map(
                {1: "Toxic to humans", 0: "Safe"})

        # Generate molecule images for top 10
        mol_images = []
        for i, mol in enumerate(mol_list_ranked[:10]):
            img_b64 = mol_to_b64(mol)
            if img_b64:
                cid = str(results_display.iloc[i].get("Compound_ID", f"#{i+1}"))
                mol_images.append({"id": cid, "image": img_b64})

        preview_cols = ["Rank", "Compound_ID", smiles_col, "Chemical_Class", "Source_File"]
        for c in ["Wiener", "Zagreb1", "Zagreb2", "Balaban_RDKit",
                  "Activity_Prediction", "Activity_Score", "Activity_Predicted_Label",
                  "Toxicity_Prediction", "Toxicity_Score", "Toxicity_Predicted_Label",
                  "Safety_Score", "safety_score", "Priority_Score", "priority_score",
                  "Max_Train_Similarity", "In_Applicability_Domain", "Identical_to_Training"]:
            if c in results_display.columns:
                preview_cols.append(c)
        preview = results_display[preview_cols].to_dict(orient="records")
        columns = list(preview_cols)

        return render_template(
            "ranking_result.html",
            preview=preview, columns=columns,
            mol_images=mol_images,
            model_name=selected_model,
            tasks=" + ".join(tasks_found),
            result_filename=result_path.name,
            top15_filename=top15_path.name,
            session_id=session.get("session_id"),
            deduplicated=deduplicate,
            formula_display=formula_display,
            formula_name=formula,
        )

    except Exception as e:
        flash(f"Error: {e}", "error")
        return redirect(url_for("ranking"))


# ── SETTINGS ROUTE — Manage Trained Models ─────────────────────────────────

@app.route("/settings")
@login_required
def settings():
    """Show all trained models with option to delete."""
    models = list_available_models()
    # Get file sizes + ownership info
    model_info = {}
    for name, paths in models.items():
        info = {"name": name, "tasks": {}, "owner": model_owner(name),
                "can_delete": can_delete_model(name, current_user),
                "protected": name.lower() in PROTECTED_MODELS}
        for task, path_str in paths.items():
            p = Path(path_str)
            size_kb = p.stat().st_size / 1024 if p.exists() else 0
            info["tasks"][task] = {"path": path_str, "size_kb": round(size_kb, 1)}
        model_info[name] = info
    return render_template("settings.html", models=model_info)


VALID_THEMES = {"botanical", "mintjulep", "clinical", "crablox"}


@app.route("/settings/theme", methods=["POST"])
@login_required
def set_theme():
    """Persist the logged-in user's theme preference (per-user, not global)."""
    data = request.get_json(silent=True) or {}
    theme = data.get("theme", "")
    if theme not in VALID_THEMES:
        return jsonify({"ok": False, "error": "Unknown theme"}), 400
    User.set_theme(current_user.id, theme)
    return jsonify({"ok": True, "theme": theme})


@app.route("/delete/<model_name>", methods=["POST"])
@login_required
def delete_model(model_name):
    """Delete both activity and toxicity models for a given name.

    Only the model's owner or an admin may delete it.
    """
    # Permission check (owner or admin; protected models are admin-only)
    if not can_delete_model(model_name, current_user):
        if model_name.lower() in PROTECTED_MODELS:
            flash(f"Cannot delete the '{model_name}' model. It is protected.", "error")
        else:
            flash("You can only delete your own trained models.", "error")
        return redirect(url_for("settings"))

    model_dir = app.config["MODEL_FOLDER"]
    deleted = []
    for prefix in ("activity_", "toxicity_"):
        path = model_dir / f"{prefix}{model_name}.pkl"
        if path.exists():
            path.unlink()
            deleted.append(path.name)
    if deleted:
        flash(f"Deleted: {', '.join(deleted)}", "success")
        # Clean up ownership record
        owners = get_model_owners()
        if model_name in owners:
            del owners[model_name]
            with open(model_dir / MODEL_OWNERS_FILE, "w") as f:
                json.dump(owners, f, indent=2)
    else:
        flash(f"No models found for '{model_name}'.", "error")
    return redirect(url_for("settings"))


# ── AI EXPLAIN ENDPOINT (SSE Streaming) ────────────────────────────────────

@app.route("/explain", methods=["GET"])
@login_required
def explain():
    """
    Stream an AI-generated explanation of the last prediction results.
    Uses Server-Sent Events for real-time streaming.
    """
    import json as _json

    summary_json = session.get("prediction_summary")
    if not summary_json:
        return jsonify({"error": "No prediction results found. Run a prediction first."}), 400

    prediction_summary = _json.loads(summary_json)

    def generate():
        for event in explain_stream(prediction_summary):
            yield event

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── DOWNLOAD ROUTE ──────────────────────────────────────────────────────────

@app.route("/download/<session_id>/<filename>")
@login_required
def download(session_id, filename):
    """Serve a result file for download."""
    path = app.config["SESSION_FOLDER"] / session_id / secure_filename(filename)
    if not path.exists():
        flash("File not found. It may have been cleaned up.", "error")
        return redirect(url_for("index"))
    return send_file(path, as_attachment=True, download_name=filename)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  🧬  CRABLOX — Web Interface")
    print("  Open:  http://localhost:5001")
    print("=" * 55 + "\n")
    app.run(host="0.0.0.0", port=5001, debug=True)
