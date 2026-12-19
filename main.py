# ==============================================================================
# مشروع تعلم الآلة: تشخيص سرطان الثدي (Breast Cancer Wisconsin Diagnostic)
# Analyse de données médicales : ACP/ACI + KNN, Arbre de décision, SVM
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
PLOTS_DIR.mkdir(exist_ok=True)  # إنشاء مجلد الصور إذا لم يكن موجوداً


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

# تجميع أسماء الأعمدة الـ 32: رقم المريض (id) + التشخيص (diagnosis) + 30 خاصية
columns = (
    ["id", "diagnosis"]
    + [f"{f}_mean" for f in base_features]
    + [f"{f}_se" for f in base_features]
    + [f"{f}_worst" for f in base_features]
)

# قراءة ملف البيانات وتحويله إلى جدول (DataFrame) باستخدام pandas
df = pd.read_csv(DATA_PATH, header=None, names=columns)

# حفظ نسخة نظيفة بأسماء الأعمدة بصيغة CSV حتى يمكنك فتحها بسهولة في Excel
df.to_csv(CLEAN_CSV_PATH, index=False)

# طباعة المعلومات الأساسية عن قاعدة البيانات
print(f"عدد المرضى (الصفوف): {df.shape[0]}")
print(f"عدد الأعمدة الكلي: {df.shape[1]} (id + diagnosis + 30 خاصية رقمية)")

counts = df["diagnosis"].value_counts()
print(f"حالات حميدة Benign (B):   {counts['B']} مريض ({counts['B'] / len(df) * 100:.1f}%)")
print(f"حالات خبيثة Malignant (M): {counts['M']} مريض ({counts['M'] / len(df) * 100:.1f}%)")

print("\nملخص إحصائي لأول 5 خصائص (المتوسط، الانحراف، الأصغر، الأكبر):")
print(df[["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean"]].describe().round(2))

# رسم بياني لتوزيع الحالات (حميد مقابل خبيث) وحفظه كصورة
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

# 1. التحقق من القيم المفقودة (Missing Values) والصفوف المكررة (Duplicates)
missing_count = df.isnull().sum().sum()
duplicate_count = df.duplicated().sum()
print(f"عدد القيم المفقودة (Missing values): {missing_count}")
print(f"عدد الصفوف المكررة (Duplicates):     {duplicate_count}")

# 2. حذف عمود رقم المريض (id) لأنه مجرد رقم تعريفي لا يساعد في تشخيص المرض
df = df.drop(columns=["id"])

# 3. تحويل التشخيص من حروف إلى أرقام لأن الخوارزميات تفهم الأرقام فقط:
#    M (خبيث / Malignant) -> 1 (الحالة الموجبة التي نريد اكتشافها!)
#    B (حميد / Benign)    -> 0
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
print("تم حذف عمود id وتحويل التشخيص بنجاح: M -> 1 (خبيث)، B -> 0 (حميد)")


# ------------------------------------------------------------------------------
# الخطوة 3: تقسيم وتوحيد البيانات (Préparer BDD : Séparer les data & Standardisation)
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 3: تقسيم وتوحيد البيانات (Séparer les data & Standardisation)")
print("=" * 70)

# فصل البيانات إلى:
# X = الخصائص الطبية الـ 30 (المدخلات)
# y = التشخيص 0 أو 1 (المخرج الذي نريد توقعه)
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

# تقسيم البيانات إلى: 80% للتدريب (Train) و 20% للاختبار (Test)
# stratify=y تضمن بقاء نفس نسبة الحالات الخبيثة والحميدة في التدريب والاختبار
# random_state=42 تجعل التقسيم ثابتاً في كل مرة تشغل فيها البرنامج
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"بيانات التدريب (Train): {X_train.shape[0]} مريض")
print(f"بيانات الاختبار (Test): {X_test.shape[0]} مريض")

# توحيد مقياس القيم (Standardisation / Normalisation):
# مثلاً المساحة (area) تصل إلى 2500 بينما النعومة (smoothness) حوالي 0.08
# لذلك نجعل كل الخصائص بمتوسط 0 وانحراف معياري 1 حتى لا تطغى الأرقام الكبيرة على الصغيرة
# مهم: نطبق fit_transform على التدريب فقط، ثم transform على الاختبار لتجنب تسرب البيانات (Data Leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("تم توحيد مقياس جميع الخصائص بنجاح باستخدام StandardScaler.")


# ------------------------------------------------------------------------------
# الخطوة 4: تقليص الأبعاد باستخدام ACP و ACI (Application de ACP ou ACI)
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 4: تقليص الأبعاد باستخدام ACP (PCA) و ACI (ICA)")
print("=" * 70)

# (أ) رسم البيانات في بعدين فقط (2D) باستخدام ACP لنرى الفصل بين الحميد والخبيث بالعين
pca_2d = PCA(n_components=2, random_state=42)
X_train_2d = pca_2d.fit_transform(X_train_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(X_train_2d[y_train == 0, 0], X_train_2d[y_train == 0, 1],
            c="#2ecc71", label="Benign (0)", alpha=0.7, edgecolors="k", linewidths=0.4)
plt.scatter(X_train_2d[y_train == 1, 0], X_train_2d[y_train == 1, 1],
            c="#e74c3c", label="Malignant (1)", alpha=0.7, edgecolors="k", linewidths=0.4)
plt.xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0] * 100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1] * 100:.1f}% variance)")
plt.title("ACP (PCA) 2D Projection - Benign vs Malignant")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_pca_2d.png", dpi=150)
plt.close()

# (ب) تطبيق ACP للاحتفاظ بـ 95% من المعلومات الأصلية (يقلص 30 خاصية إلى 10 مركبات فقط!)
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

n_components = pca.n_components_
total_variance = pca.explained_variance_ratio_.sum() * 100
print(f"ACP (PCA): تم تقليص الخصائص من 30 إلى {n_components} مركبات رئيسية مع الاحتفاظ بـ {total_variance:.2f}% من المعلومات.")

# رسم منحنى التباين التراكمي (Explained Variance) لـ ACP
pca_full = PCA(random_state=42).fit(X_train_scaled)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_) * 100

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker="o", markersize=4, color="#2980b9")
plt.axhline(y=95, color="#e74c3c", linestyle="--", label="95% Variance Threshold")
plt.axvline(x=n_components, color="#27ae60", linestyle="--", label=f"{n_components} Components")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("ACP (PCA) - Cumulative Explained Variance")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_pca_variance.png", dpi=150)
plt.close()

# (ج) تطبيق ACI (FastICA) بنفس عدد المركبات للمقارنة (مذكورة في الملاحظات: ACP ou ACI)
ica = FastICA(n_components=n_components, random_state=42, max_iter=1000)
X_train_ica = ica.fit_transform(X_train_scaled)
X_test_ica = ica.transform(X_test_scaled)
print(f"ACI (FastICA): تم استخراج {n_components} مركبات مستقلة للمقارنة مع ACP.")


# ------------------------------------------------------------------------------
# الخطوة 5: تدريب واختبار الخوارزميات الثلاث (KNN, Arbre de décision, SVM)
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 5: تدريب واختبار النماذج (KNN - Arbre de décision - SVM)")
print("=" * 70)

# تعريف الخوارزميات الثلاث من دفتر المحاضرة
models = {
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "SVM (Linear)": SVC(kernel="linear", random_state=42),
}

confusion_matrices = {}

# تدريب واختبار كل خوارزمية وحساب المقاييس الطبية المهمة
for name, model in models.items():
    # 1. تدريب النموذج على بيانات التدريب بعد ACP
    model.fit(X_train_pca, y_train)

    # 2. توقع التشخيص لمرضى الاختبار (الذين لم يرهم النموذج من قبل)
    y_pred = model.predict(X_test_pca)

    # 3. حساب المقاييس الأساسية والمقاييس الطبية
    acc = accuracy_score(y_test, y_pred) * 100
    recall = recall_score(y_test, y_pred) * 100       # الحساسية (Sensitivity): كم سرطان خبيث اكتشفناه؟
    precision = precision_score(y_test, y_pred) * 100 # الدقة الموجبة
    cm = confusion_matrix(y_test, y_pred)             # مصفوفة الارتباك
    tn, fp, fn, tp = cm.ravel()
    specificity = (tn / (tn + fp)) * 100              # الخصوصية: كم حالة حميدة ميزناها بشكل صحيح؟

    confusion_matrices[name] = cm

    print(f"\n--- {name} ---")
    print(f"  الدقة الكلية (Accuracy):          {acc:.2f}%")
    print(f"  الحساسية للسرطان (Sensitivity):   {recall:.2f}%  (اكتشف {tp} من أصل {tp + fn} حالة خبيثة)")
    print(f"  الخصوصية للحميد (Specificity):    {specificity:.2f}%  (ميز {tn} من أصل {tn + fp} حالة حميدة)")
    print(f"  الدقة الموجبة (Precision):        {precision:.2f}%")
    print(f"  أخطاء خطيرة (False Negatives):    {fn}  <-- مرضى سرطان أخطأ البرنامج وقال عنهم حميد!")
    print(f"  إنذارات كاذبة (False Positives):  {fp}  <-- حالات حميدة طلب لها فحصاً إضافياً")

# مقارنة سريعة بين ACP و ACI باستخدام SVM
svm_ica = SVC(kernel="linear", random_state=42)
svm_ica.fit(X_train_ica, y_train)
y_pred_ica = svm_ica.predict(X_test_ica)
acc_ica = accuracy_score(y_test, y_pred_ica) * 100
recall_ica = recall_score(y_test, y_pred_ica) * 100
print("\n--- مقارنة سريعة: ACP مقابل ACI مع خوارزمية SVM ---")
print(f"  SVM + ACI (FastICA): الدقة الكلية = {acc_ica:.2f}% | الحساسية (Sensitivity) = {recall_ica:.2f}%")

# رسم مصفوفات الارتباك الثلاث بجانب بعضها في صورة واحدة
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

    # كتابة الأرقام داخل كل خانة من المصفوفة
    threshold = cm.max() / 2
    for row in range(2):
        for col in range(2):
            color = "white" if cm[row, col] > threshold else "black"
            ax.text(col, row, str(cm[row, col]),
                    ha="center", va="center", color=color, fontsize=13, fontweight="bold")

plt.suptitle("Confusion Matrices (After ACP / PCA)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_confusion_matrices.png", dpi=150)
plt.close()


# ------------------------------------------------------------------------------
# الخطوة 6: شجرة قرار طبية مبسطة للدفاع عن البرنامج أمام الطبيب
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("الخطوة 6: شجرة قرار طبية قابلة للتفسير أمام الطبيب (Explicabilité)")
print("=" * 70)

# ندرب شجرة قرار صغيرة (عمق 3 فقط) على القياسات الطبية الأصلية بدون ACP
# لماذا؟ حتى نعرض للطبيب قواعد طبية واضحة (مثل نصف القطر والمساحة) بدل أرقام غامضة!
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
plt.savefig(PLOTS_DIR / "05_doctor_decision_tree.png", dpi=150)
plt.close()

print(f"\nتم بنجاح! جميع الرسومات البيانية محفوظة داخل المجلد:\n{PLOTS_DIR}")
