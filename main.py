# ==============================================================================
# مشروع تعلم الآلة: تشخيص سرطان الثدي (Breast Cancer Wisconsin Diagnostic)
# كل طريقة تعمل لوحدها بشكل مستقل:
#   - ACP لوحدها (PCA Alone)
#   - ACI لوحدها (FastICA Alone)
#   - KNN لوحده | Arbre de décision لوحدها | SVM لوحده (على الخصائص الـ 30 مباشرة)
# مكتوب بطريقة بسيطة جداً ومشروحة بالعربية للمبتدئين في بايثون
# ==============================================================================

# ------------------------------------------------------------------------------
# الخطوة 0: استيراد المكتبات اللازمة (Import Libraries)
# ------------------------------------------------------------------------------
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # لحفظ الرسومات كصور PNG مباشرة بدون فتح نوافذ تعطل البرنامج
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# أدوات تعلم الآلة من مكتبة scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FastICA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix

#ggggggggggggggggggggggggggggggggg
#kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# تحديد مسار مجلد المشروع تلقائياً حتى يعمل الكود من أي مكان
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "wdbc.data"
CLEAN_CSV_PATH = BASE_DIR / "data" / "breast_cancer_clean.csv"
PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


# ------------------------------------------------------------------------------
# الخطوة 1: تحميل ووصف قاعدة البيانات (Description de la base de données)
# ------------------------------------------------------------------------------
print("=" * 70)
print("الخطوة 1: وصف قاعدة البيانات (Description de la base de données)")
print("=" * 70)

# قاعدة البيانات تحتوي على 10 خصائص طبية للخلية، ولكل خاصية 3 قياسات:
# المتوسط (mean) + الخطأ المعياري (se) + أسوأ/أكبر قيمة (worst) = 30 خاصية
base_features = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension"
]

columns = (
    ["id", "diagnosis"]
    + [f"{f}_mean" for f in base_features]
    + [f"{f}_se" for f in base_features]
    + [f"{f}_worst" for f in base_features]
)

# قراءة ملف البيانات وتحويله إلى جدول (DataFrame) باستخدام pandas
df = pd.read_csv(DATA_PATH, header=None, names=columns)

# حفظ نسخة نظيفة بأسماء الأعمدة بصيغة CSV لفتحها بسهولة في Excel
df.to_csv(CLEAN_CSV_PATH, index=False)

print(f"عدد المرضى (الصفوف): {df.shape[0]}")
print(f"عدد الأعمدة الكلي: {df.shape[1]} (id + diagnosis + 30 خاصية رقمية)")

counts = df["diagnosis"].value_counts()
print(f"حالات حميدة Benign (B):   {counts['B']} مريض ({counts['B'] / len(df) * 100:.1f}%)")
print(f"حالات خبيثة Malignant (M): {counts['M']} مريض ({counts['M'] / len(df) * 100:.1f}%)")

print("\nملخص إحصائي لأول 5 خصائص:")
print(df[["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean"]].describe().round(2))

# رسم بياني لتوزيع الحالات (حميد مقابل خبيث)
plt.figure(figsize=(6, 4))
labels = ["Benign (B)", "Malignant (M)"]
values = [counts["B"], counts["M"]]
bars = plt.bar(labels, values, color=["#2ecc71", "#e74c3c"], width=0.5)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height + 6, str(int(height)),
             ha="center", va="bottom", fontweight="bold")
plt.title("Class Distribution - Breast Cancer Wisconsin (N=569)")
plt.ylabel("Number of Patients")
plt.ylim(0, max(values) + 50)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_class_distribution.png", dpi=150)
plt.close()


# ------------------------------------------------------------------------------
# الخطوة 2: المعالجة الأولية للبيانات (Prétraitement)
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 2: المعالجة الأولية للبيانات (Prétraitement)")
print("=" * 70)

missing_count = df.isnull().sum().sum()
duplicate_count = df.duplicated().sum()
print(f"عدد القيم المفقودة (Missing values): {missing_count}")
print(f"عدد الصفوف المكررة (Duplicates):     {duplicate_count}")

# حذف عمود id لأنه مجرد رقم تعريفي لا يساعد في التشخيص
df = df.drop(columns=["id"])

# تحويل التشخيص من حروف إلى أرقام:
# M (خبيث / Malignant) -> 1
# B (حميد / Benign)    -> 0
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
print("تم حذف عمود id وتحويل التشخيص بنجاح: M -> 1 (خبيث)، B -> 0 (حميد)")


# ------------------------------------------------------------------------------
# الخطوة 3: تقسيم وتوحيد البيانات (Séparer les data & Standardisation)
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 3: تقسيم وتوحيد البيانات (Séparer les data & Standardisation)")
print("=" * 70)

# X = الخصائص الـ 30 | y = التشخيص (0 أو 1)
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

# تقسيم البيانات إلى 80% للتدريب (455 مريض) و 20% للاختبار (114 مريض)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"بيانات التدريب (Train): {X_train.shape[0]} مريض")
print(f"بيانات الاختبار (Test): {X_test.shape[0]} مريض")

# توحيد مقياس البيانات للتدريب والاختبار (fit على التدريب فقط لتجنب تسرب البيانات)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# توحيد كل البيانات X (بدون استخدام y) لاستعمالها في التحليل غير الخاضع للإشراف:
# ACP لوحدها و ACI لوحدها
X_all_scaled = StandardScaler().fit_transform(X)
print("تم توحيد مقياس الخصائص بنجاح باستخدام StandardScaler.")


# ------------------------------------------------------------------------------
# الخطوة 4: تطبيق ACP لوحدها (ACP Seule / PCA Alone)
# تحليل مستقل لتلخيص وعرض البيانات بدون ربطه مع KNN أو Tree أو SVM
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 4: تطبيق ACP لوحدها (ACP Seule / PCA Alone)")
print("=" * 70)

# (أ) إسقاط البيانات في بعدين (2D) باستخدام ACP لوحدها
pca_2d = PCA(n_components=2, random_state=42)
X_acp_2d = pca_2d.fit_transform(X_all_scaled)
pc1_var = pca_2d.explained_variance_ratio_[0] * 100
pc2_var = pca_2d.explained_variance_ratio_[1] * 100
print(f"ACP في بعدين (2D): المركبة الأولى PC1={pc1_var:.2f}% | الثانية PC2={pc2_var:.2f}% | المجموع={pc1_var + pc2_var:.2f}%")

plt.figure(figsize=(7, 5))
plt.scatter(X_acp_2d[y == 0, 0], X_acp_2d[y == 0, 1],
            c="#2ecc71", label="Benign (0)", alpha=0.7, edgecolors="k", linewidths=0.4)
plt.scatter(X_acp_2d[y == 1, 0], X_acp_2d[y == 1, 1],
            c="#e74c3c", label="Malignant (1)", alpha=0.7, edgecolors="k", linewidths=0.4)
plt.xlabel(f"PC1 ({pc1_var:.1f}% variance)")
plt.ylabel(f"PC2 ({pc2_var:.1f}% variance)")
plt.title("ACP (PCA) Alone - 2D Projection")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_acp_2d.png", dpi=150)
plt.close()

# (ب) حساب عدد المركبات اللازمة للاحتفاظ بـ 95% من المعلومات في ACP لوحدها
pca_95 = PCA(n_components=0.95, random_state=42)
X_acp_95 = pca_95.fit_transform(X_all_scaled)
n_comp_95 = pca_95.n_components_
var_95 = pca_95.explained_variance_ratio_.sum() * 100
print(f"ACP (95%): يمكن ضغط 30 خاصية إلى {n_comp_95} مركبات رئيسية مع الاحتفاظ بـ {var_95:.2f}% من المعلومات.")

pca_full = PCA(random_state=42).fit(X_all_scaled)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_) * 100

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker="o", markersize=4, color="#2980b9")
plt.axhline(y=95, color="#e74c3c", linestyle="--", label="95% Variance Threshold")
plt.axvline(x=n_comp_95, color="#27ae60", linestyle="--", label=f"{n_comp_95} Components")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("ACP (PCA) Alone - Cumulative Explained Variance")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_acp_variance.png", dpi=150)
plt.close()


# ------------------------------------------------------------------------------
# الخطوة 5: تطبيق ACI لوحدها (ACI Seule / FastICA Alone)
# تحليل مستقل لاستخراج المركبات المستقلة إحصائياً بدون ربطه بأي مصنف
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 5: تطبيق ACI لوحدها (ACI Seule / FastICA Alone)")
print("=" * 70)

# استخراج مركبتين مستقلتين (IC1 و IC2) لعرض البيانات في بعدين (2D)
ica_2d = FastICA(n_components=2, random_state=42, max_iter=1000)
X_aci_2d = ica_2d.fit_transform(X_all_scaled)
print(f"ACI في بعدين (2D): تم تحويل البيانات من {X_all_scaled.shape} إلى {X_aci_2d.shape} (مركبتين مستقلتين IC1 و IC2).")

# استخراج 10 مركبات مستقلة أيضاً كتجربة لتقليص الأبعاد باستخدام ACI لوحدها
ica_10 = FastICA(n_components=10, random_state=42, max_iter=1000)
X_aci_10 = ica_10.fit_transform(X_all_scaled)
print(f"ACI (10 مركبات): تم استخراج {X_aci_10.shape[1]} مركبات مستقلة إحصائياً بشكل مستقل تماماً.")

# رسم بياني للبيانات بعد ACI لوحدها
plt.figure(figsize=(7, 5))
plt.scatter(X_aci_2d[y == 0, 0], X_aci_2d[y == 0, 1],
            c="#2ecc71", label="Benign (0)", alpha=0.7, edgecolors="k", linewidths=0.4)
plt.scatter(X_aci_2d[y == 1, 0], X_aci_2d[y == 1, 1],
            c="#e74c3c", label="Malignant (1)", alpha=0.7, edgecolors="k", linewidths=0.4)
plt.xlabel("Independent Component 1 (IC1)")
plt.ylabel("Independent Component 2 (IC2)")
plt.title("ACI (FastICA) Alone - 2D Independent Components")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_aci_2d.png", dpi=150)
plt.close()


# ------------------------------------------------------------------------------
# الخطوة 6: تدريب واختبار كل خوارزمية لوحدها (بدون ACP وبدون ACI)
# KNN لوحده | Decision Tree لوحدها | SVM لوحده — على الـ 30 خاصية الأصلية مباشرة
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 6: التصنيف المستقل (KNN لوحده - Decision Tree لوحدها - SVM لوحده)")
print("ملاحظة: جميع النماذج مدربة مباشرة على الخصائص الـ 30 الأصلية بدون ACP أو ACI")
print("=" * 70)

models = {
    "KNN Alone (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree Alone": DecisionTreeClassifier(max_depth=4, random_state=42),
    "SVM Alone (Linear)": SVC(kernel="linear", random_state=42),
}

confusion_matrices = {}

for name, model in models.items():
    # 1. تدريب الخوارزمية لوحدها مباشرة على بيانات التدريب (30 خاصية)
    model.fit(X_train_scaled, y_train)

    # 2. اختبار الخوارزمية على مرضى الاختبار (114 مريضاً لم ترهم من قبل)
    y_pred = model.predict(X_test_scaled)

    # 3. حساب المقاييس الطبية الأساسية
    acc = accuracy_score(y_test, y_pred) * 100
    recall = recall_score(y_test, y_pred) * 100       # الحساسية للسرطان الخبيث
    precision = precision_score(y_test, y_pred) * 100 # الدقة الموجبة
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = (tn / (tn + fp)) * 100              # الخصوصية للحميد

    confusion_matrices[name] = cm

    print(f"\n--- {name} ---")
    print(f"  الدقة الكلية (Accuracy):          {acc:.2f}%")
    print(f"  الحساسية للسرطان (Sensitivity):   {recall:.2f}%  (اكتشف {tp} من أصل {tp + fn} حالة خبيثة)")
    print(f"  الخصوصية للحميد (Specificity):    {specificity:.2f}%  (ميز {tn} من أصل {tn + fp} حالة حميدة)")
    print(f"  الدقة الموجبة (Precision):        {precision:.2f}%")
    print(f"  أخطاء خطيرة (False Negatives):    {fn}  <-- مرضى سرطان أخطأ البرنامج وقال عنهم حميد!")
    print(f"  إنذارات كاذبة (False Positives):  {fp}  <-- حالات حميدة طلب لها فحصاً إضافياً")

# رسم مصفوفات الارتباك الثلاث للنماذج المستقلة بجانب بعضها
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
class_labels = ["Benign (0)", "Malignant (1)"]

for ax, (name, cm) in zip(axes, confusion_matrices.items()):
    ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(name, fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_labels, fontsize=9)
    ax.set_yticklabels(class_labels, fontsize=9)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    threshold = cm.max() / 2
    for row in range(2):
        for col in range(2):
            color = "white" if cm[row, col] > threshold else "black"
            ax.text(col, row, str(cm[row, col]),
                    ha="center", va="center", color=color, fontsize=13, fontweight="bold")

plt.suptitle("Confusion Matrices - Standalone Models (30 Features, No ACP/ACI)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_confusion_matrices.png", dpi=150)
plt.close()


# ------------------------------------------------------------------------------
# الخطوة 7: شجرة قرار طبية مبسطة للدفاع عن البرنامج أمام الطبيب
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 7: شجرة قرار طبية قابلة للتفسير أمام الطبيب (Explicabilité)")
print("=" * 70)

doctor_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
doctor_tree.fit(X_train, y_train)
doctor_acc = accuracy_score(y_test, doctor_tree.predict(X_test)) * 100
print(f"دقة شجرة القرار الطبية المبسطة (عمق 3): {doctor_acc:.2f}%")

plt.figure(figsize=(16, 8))
plot_tree(
    doctor_tree,
    feature_names=list(X.columns),
    class_names=["Benign (B)", "Malignant (M)"],
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Interpretable Medical Decision Tree (For Doctor Review)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "06_doctor_decision_tree.png", dpi=150)
plt.close()

print(f"\nتم بنجاح! جميع الرسومات البيانية (6 صور) محفوظة داخل المجلد:\n{PLOTS_DIR}")
