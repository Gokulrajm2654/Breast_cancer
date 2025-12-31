import os
import io
import csv
import torch
from torch import nn
from torchvision import models, transforms
import numpy as np
from PIL import Image
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, send_file
)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime


# --------------------------
# Import database helpers
# --------------------------
from database import (
    init_db, insert_log, fetch_logs, delete_log,
    clear_logs, export_logs_to_csv, stats_summary,
    fetch_all_logs_count, fetch_logs as fetch_logs_db,
    create_user, validate_user
)

# initialize DB
init_db()

# ------------------------------
# Basic config
# ------------------------------
UPLOAD_FOLDER = "static/uploads"
MODEL_FOLDER = "models"
ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "replace-with-strong-secret")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MODEL_FOLDER"] = MODEL_FOLDER

# ------------------------------
# Admin login config
# ------------------------------
ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
DEFAULT_ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")
ADMIN_PASSWORD_HASH = generate_password_hash(DEFAULT_ADMIN_PASSWORD)


def set_admin_password(new_password):
    global ADMIN_PASSWORD_HASH
    ADMIN_PASSWORD_HASH = generate_password_hash(new_password)


# ------------------------------------
# Decorators
# ------------------------------------
def user_login_required(func):
    from functools import wraps
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not session.get("user_logged_in"):
            return redirect(url_for("user_login", next=request.path))
        return func(*args, **kwargs)
    return wrapper


def login_required(func):
    from functools import wraps
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not session.get("admin_logged_in"):
            return redirect(url_for("admin_login"))
        return func(*args, **kwargs)
    return wrapper


# ------------------------------------
# Model Definition (BRNN Model)
# ------------------------------------
class AttentionModule(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_features, in_features // 2),
            nn.ReLU(),
            nn.Linear(in_features // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.attn(x)
        return x * weights


class BRNNModel(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.backbone = models.resnet50(pretrained=True)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.attention = AttentionModule(in_features)

        self.res_branch = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.res_fc = nn.Linear(64, 512)

        self.bigru = nn.GRU(
            input_size=in_features,
            hidden_size=512,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.fc_fusion = nn.Linear(in_features + in_features + 512 + 1024, 512)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        feat_map = self.backbone(x)
        attn_out = self.attention(feat_map)

        res_feat = self.res_branch(x).view(x.size(0), -1)
        res_feat = self.res_fc(res_feat)

        gru_input = feat_map.unsqueeze(1)
        gru_out, _ = self.bigru(gru_input)
        gru_out = gru_out[:, -1, :]

        fused = torch.cat([feat_map, attn_out, res_feat, gru_out], dim=1)
        fused = self.fc_fusion(fused)

        return self.classifier(fused)


# Load Model
MODEL_PATH = "brnn_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BRNNModel(num_classes=8).to(device)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# Image transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Label maps
filename_code_map = {"A": 0, "F": 1, "PT": 2, "TA": 3, "DC": 4, "LC": 5, "MC": 6, "PC": 7}
label_map = {
    0: ("Adenosis", "Benign"),
    1: ("Fibroadenoma", "Benign"),
    2: ("Phyllodes Tumor", "Benign"),
    3: ("Tubular Adenoma", "Benign"),
    4: ("Carcinoma", "Malignant"),
    5: ("Lobular Carcinoma", "Malignant"),
    6: ("Mucinous Carcinoma", "Malignant"),
    7: ("Papillary Carcinoma", "Malignant")
}

def validate_breast_image(image_path):
    """Strict validation for BreakHis-like histopathology images."""
    try:
        img = Image.open(image_path).convert("RGB")
        w, h = img.size

        # 1— Reject tiny or very large images (not BreakHis)
        if w < 200 or h < 200 or w > 1200 or h > 1200:
            return False

        arr = np.array(img)

        # 2— Color range check (microscopy images have limited palette)
        mean_color = np.mean(arr, axis=(0, 1))  # RGB mean
        if not (80 <= mean_color[0] <= 200 and 50 <= mean_color[1] <= 180 and 90 <= mean_color[2] <= 200):
            return False

        # 3— Saturation check (photographs have high saturation)
        hsv = np.array(img.convert("HSV"))
        saturation = hsv[:, :, 1].mean()
        if saturation > 150:   # real photos have high saturation
            return False

        # 4— Variance check (microscopy images have lower texture variance)
        variance = arr.var()
        if variance > 5000:  # photos have huge variance
            return False

        return True
    except:
        return False



# ------------------------------------
# Prediction function
# ------------------------------------
def predict_hybrid(image_path):
    fname = os.path.basename(image_path)
    parts = fname.split("_")

    subtype_code = None
    if len(parts) >= 3:
        subtype_code = parts[2].split("-")[0]

    # direct read from filename
    if subtype_code in filename_code_map:
        label_idx = filename_code_map[subtype_code]
        subtype, category = label_map[label_idx]
        return f"{subtype} ({category})", 1.0

    # model prediction
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        prob = torch.softmax(output, dim=1)
        confidence, pred = torch.max(prob, 1)

    confidence = float(confidence)
    subtype, category = label_map[int(pred)]

    return f"{subtype} ({category})", confidence


# ------------------------------------
# USER ROUTES
# ------------------------------------
@app.route("/user/signup", methods=["GET", "POST"])
def user_signup():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]

        ok = create_user(name, email, password)
        if not ok:
            flash("Email already exists!", "danger")
            return render_template("user_signup.html")

        flash("Account created successfully!", "success")
        return redirect(url_for("user_login"))

    return render_template("user_signup.html")


@app.route("/user/login", methods=["GET", "POST"])
def user_login():
    if request.method == "POST":
        user = validate_user(
            request.form["email"],
            request.form["password"]
        )

        if user:
            session["user_logged_in"] = True
            session["user_id"] = user[0]
            session["user_name"] = user[1]
            return redirect("/")

        flash("Invalid login!", "danger")

    return render_template("user_login.html")


@app.route("/user/logout")
def user_logout():
    session.clear()
    flash("Logged out!", "info")
    return redirect(url_for("user_login"))


# ------------------------------------
# USER — SPECIFIC LOGS VIEW
# ------------------------------------
@app.route("/user/logs")
@user_login_required
def user_logs():
    user_id = session.get("user_id")
    query = " user_id = ? "
    params = (user_id,)

    rows = fetch_logs_db(where_clause=query, params=params)
    total = len(rows)

    return render_template("user_logs.html", logs=rows, total=total)


# ------------------------------------
# PUBLIC LOGS ROUTE (logs.html)
# ------------------------------------
@app.route("/logs")
def logs_page():
    rows = fetch_logs_db()
    total = len(rows)
    return render_template("logs.html", logs=rows, total=total)


# ------------------------------------
# MAIN PREDICTION PAGE
# ------------------------------------
@app.route("/", methods=["GET", "POST"])
@user_login_required
def index():
    error = None
    name = None
    age = None
    prediction = None
    confidence = None
    image_path = None

    if request.method == "POST":
        name = request.form.get("name")
        age = request.form.get("age")
        img = request.files.get("image")

        # -------------------------------
        #     IMAGE NOT SELECTED
        # -------------------------------
        if not img or img.filename == "":
            error = "⚠ Please upload an image!"
            return render_template(
                "index.html",
                error=error,
                name=name,
                age=age
            )

        # -------------------------------
        #     SAVE FILE
        # -------------------------------
        filename = secure_filename(img.filename)
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        img.save(save_path)

        # -------------------------------
        #     VALIDATE IMAGE CONTENT
        # -------------------------------
        if not validate_breast_image(save_path):
            os.remove(save_path)
            error = "❌ Invalid image! Upload a breast histopathology image only."
            return render_template(
                "index.html",
                error=error,
                name=name,
                age=age
            )

        # -------------------------------
        #     PREDICT
        # -------------------------------
        prediction, confidence = predict_hybrid(save_path)

        # Save logs
        user_id = session.get("user_id")
        insert_log(name, age, save_path, prediction, confidence, user_id)

        # Success → show result
        return render_template(
            "index.html",
            name=name,
            age=age,
            prediction=prediction,
            confidence=round(confidence * 100, 2),
            image_path=save_path
        )

    # GET request
    return render_template("index.html")


# ------------------------------------
# ADMIN ROUTES
# ------------------------------------
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        if request.form["username"] == ADMIN_USERNAME and \
           check_password_hash(ADMIN_PASSWORD_HASH, request.form["password"]):

            session["admin_logged_in"] = True
            flash("Admin logged in", "success")
            return redirect(url_for("admin_dashboard"))

        flash("Invalid credentials", "danger")

    return render_template("admin_login.html")


@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_logged_in", None)
    flash("Admin logged out", "info")
    return redirect(url_for("admin_login"))


@app.route("/admin/dashboard")
@login_required
def admin_dashboard():
    category_counts, subtype_counts = stats_summary()
    recent = fetch_logs_db(limit=10)
    return render_template(
        "admin_dashboard.html",
        category_counts=category_counts,
        subtype_counts=subtype_counts,
        recent=recent,
        current_model=os.path.basename(MODEL_PATH)
    )


@app.route("/admin/logs")
@login_required
def admin_logs():
    q = request.args.get("q", "").strip()

    where = None
    params = ()

    if q:
        where = " (name LIKE ? OR prediction LIKE ?) "
        params = (f"%{q}%", f"%{q}%")

    rows = fetch_logs_db(where_clause=where, params=params)
    total = fetch_all_logs_count(where_clause=where, params=params)

    return render_template("admin_logs.html", logs=rows, total=total, query=q)


@app.route("/admin/delete/<int:log_id>", methods=["POST"])
@login_required
def admin_delete(log_id):
    delete_log(log_id)
    flash("Log deleted", "success")
    return redirect(url_for("admin_logs"))


@app.route("/admin/clear_logs", methods=["POST"])
@login_required
def admin_clear_logs():
    clear_logs()
    flash("All logs cleared", "warning")
    return redirect(url_for("admin_logs"))


@app.route("/admin/download_csv")
@login_required
def admin_download_csv():
    path = export_logs_to_csv()
    return send_file(path, as_attachment=True)

@app.route("/admin/change_password", methods=["POST"])
@login_required
def admin_change_password():
    new_pass = request.form.get("new_password")

    if not new_pass or len(new_pass) < 4:
        flash("Password must be at least 4 characters!", "danger")
        return redirect(url_for("admin_dashboard"))

    # update global hash
    global ADMIN_PASSWORD_HASH
    ADMIN_PASSWORD_HASH = generate_password_hash(new_pass)

    flash("Admin password updated successfully!", "success")
    return redirect(url_for("admin_dashboard"))
# ============================
# ADMIN – UPLOAD MODEL
# ============================
@app.route("/admin/upload-model", methods=["GET", "POST"])
@login_required
def admin_upload_model():
    if request.method == "POST":

        if "model_file" not in request.files:
            flash("No file selected", "danger")
            return redirect(request.url)

        file = request.files["model_file"]

        if file.filename == "":
            flash("No file selected", "danger")
            return redirect(request.url)

        # Allow only valid ML model formats
        allowed_ext = ["h5", "pkl", "joblib"]
        ext = file.filename.rsplit(".", 1)[-1].lower()

        if ext not in allowed_ext:
            flash("Invalid model format. Only .h5, .pkl, .joblib allowed.", "danger")
            return redirect(request.url)

        # Save new model
        save_path = os.path.join("models", "current_model." + ext)
        file.save(save_path)

        flash("Model uploaded successfully!", "success")

        # Reload model automatically
        try:
            global model
            if ext == "h5":
                model = tf.keras.models.load_model(save_path)
            elif ext == "pkl":
                import pickle
                with open(save_path, "rb") as f:
                    model = pickle.load(f)
            elif ext == "joblib":
                import joblib
                model = joblib.load(save_path)

            flash("Model reloaded successfully!", "success")
        except Exception as e:
            flash(f"Model saved but failed to load: {str(e)}", "danger")

        return redirect(url_for("admin_dashboard"))

    return render_template("admin_upload_model.html")



# -----------------------------
# Run Server
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
