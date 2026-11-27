# =====================================================
# Synthetic Dataset — ProtectED Platform (Version 3)
# Erasmus+ Internship | Jently Dixon Cecil
# Date: October 2026
# =====================================================
#
# TWO VERSIONS:
#   Clean  — no noise, 100% accuracy   → for partners
#   Noisy  — label + feature noise     → for research / report
#
# NEW STRUCTURE (from Miro board):
#   6 user types (Mental Health distinction removed)
#   15 modules (M1–M15) as output columns
#   Username column added as column A
# =====================================================

import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score
import joblib

np.random.seed(42)

# =====================================================
# STEP 1 — Define the 6 user types
# =====================================================
# Input: 4 yes/no features (1 = yes, 0 = no)
#   is_parent       — Are they a parent?
#   is_organisation — Are they an organisation user? (teacher, social worker, etc.)
#   is_other        — Are they an other user? (school nurse, psychologist, etc.)
#   is_tech         — Are they comfortable with technology?

print("STEP 1 — Defining user types...")

user_cases = [
    ({'is_parent': 1, 'is_organisation': 0, 'is_other': 0, 'is_tech': 0}, 'Parent_NonTech'),
    ({'is_parent': 1, 'is_organisation': 0, 'is_other': 0, 'is_tech': 1}, 'Parent_Tech'),
    ({'is_parent': 0, 'is_organisation': 1, 'is_other': 0, 'is_tech': 0}, 'Org_NonTech'),
    ({'is_parent': 0, 'is_organisation': 1, 'is_other': 0, 'is_tech': 1}, 'Org_Tech'),
    ({'is_parent': 0, 'is_organisation': 0, 'is_other': 1, 'is_tech': 0}, 'Other_NonTech'),
    ({'is_parent': 0, 'is_organisation': 0, 'is_other': 1, 'is_tech': 1}, 'Other_Tech'),
]

# =====================================================
# CONTENT RULES (from Miro board)
# =====================================================
# M1, M2, M3, M7, M9  — Interactive for ALL users
# M5                   — Video (non-tech) OR Text_Bullet (tech)
# M4, M6, M8, M10–M15 — depends on user type (Parent / Org / Other)

def build_content(user_type, is_tech):
    content = {}

    # Same for all users
    for m in ['M1', 'M2', 'M3', 'M7', 'M9']:
        content[m] = 'Interactive'

    # Depends on tech level
    content['M5'] = 'Text_Bullet' if is_tech else 'Video'

    # Depends on user type
    if 'Parent' in user_type:
        role = 'Parent_Interactive'
    elif 'Org' in user_type:
        role = 'Org_Interactive'
    else:
        role = 'Other_Interactive'

    for m in ['M4', 'M6', 'M8', 'M10', 'M11', 'M12', 'M13', 'M14', 'M15']:
        content[m] = role

    return content

# Build content map for all 6 user types
content_map = {}
for features, label in user_cases:
    content_map[label] = build_content(label, features['is_tech'])

all_labels = list(content_map.keys())

# =====================================================
# CLASS SIZES (from Miro board details)
# =====================================================
# Total: 368
# Parents: 140 (38%)  — NonTech 85, Tech 55
# Org:     128 (35%)  — NonTech 70, Tech 58
# Other:   100 (27%)  — NonTech 60, Tech 40

class_sizes = {
    'Parent_NonTech': 85,
    'Parent_Tech':    55,
    'Org_NonTech':    70,
    'Org_Tech':       58,
    'Other_NonTech':  60,
    'Other_Tech':     40,
}
print(f"Total users: {sum(class_sizes.values())}")
print()

# =====================================================
# STEP 2 — Build dataset (clean or noisy)
# =====================================================

def build_dataset(noisy=False, noise_rate=0.10, feature_noise=0.05, seed=42):
    np.random.seed(seed)
    dataset = []

    for features, correct_label in user_cases:
        n_rows = class_sizes[correct_label]

        for _ in range(n_rows):
            # Label noise — 10% chance of wrong label (noisy version only)
            if noisy and np.random.rand() < noise_rate:
                wrong_labels = [l for l in all_labels if l != correct_label]
                label = np.random.choice(wrong_labels)
            else:
                label = correct_label

            # Feature noise — 5% chance of flipping a feature (noisy version only)
            row_features = {}
            for key, val in features.items():
                if noisy and np.random.rand() < feature_noise:
                    row_features[key] = 1 - val  # flip 0→1 or 1→0
                else:
                    row_features[key] = val

            row = {'Username': 'placeholder'}
            row.update(row_features)
            row['User_Type'] = label
            row.update(content_map[correct_label])  # content based on true label
            dataset.append(row)

    df = pd.DataFrame(dataset)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Assign usernames after shuffle
    df['Username'] = [f'User_{i+1:04d}' for i in range(len(df))]

    # Reorder: Username first, then features, then User_Type, then modules
    module_cols = [f'M{i}' for i in range(1, 16)]
    col_order = ['Username', 'is_parent', 'is_organisation', 'is_other', 'is_tech',
                 'User_Type'] + module_cols
    df = df[col_order]

    return df

# =====================================================
# STEP 3 — Evaluate algorithms
# =====================================================

feature_cols = ['is_parent', 'is_organisation', 'is_other', 'is_tech']

def evaluate(df, name):
    print(f"  [{name}]")
    X = df[feature_cols]
    y = df['User_Type']

    knn = KNeighborsClassifier(n_neighbors=5)
    nb  = GaussianNB()

    # 5-Fold Cross Validation
    knn_cv = cross_val_score(knn, X, y, cv=5).mean() * 100
    nb_cv  = cross_val_score(nb,  X, y, cv=5).mean() * 100
    print(f"  5-Fold CV       KNN: {knn_cv:.2f}%   NB: {nb_cv:.2f}%")

    # 80/20 Fixed Split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    knn.fit(Xtr, ytr)
    nb.fit(Xtr, ytr)
    knn_f = accuracy_score(yte, knn.predict(Xte)) * 100
    nb_f  = accuracy_score(yte, nb.predict(Xte)) * 100
    print(f"  Fixed Split     KNN: {knn_f:.2f}%   NB: {nb_f:.2f}%")

    # 80/20 Random (5 seeds)
    knn_r, nb_r = [], []
    for seed in [1, 7, 13, 21, 99]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        knn.fit(Xtr, ytr); nb.fit(Xtr, ytr)
        knn_r.append(accuracy_score(yte, knn.predict(Xte)) * 100)
        nb_r.append(accuracy_score(yte, nb.predict(Xte)) * 100)
    print(f"  Random Avg      KNN: {np.mean(knn_r):.2f}%   NB: {np.mean(nb_r):.2f}%")
    print()

    return {
        'knn_cv':    round(knn_cv, 2),
        'nb_cv':     round(nb_cv, 2),
        'knn_fixed': round(knn_f, 2),
        'nb_fixed':  round(nb_f, 2),
        'knn_rand':  round(np.mean(knn_r), 2),
        'nb_rand':   round(np.mean(nb_r), 2),
    }

# =====================================================
# STEP 4 — Build, run, save
# =====================================================

print("STEP 2 — Building datasets...")
df_clean = build_dataset(noisy=False)
df_noisy = build_dataset(noisy=True)
print(f"Clean: {len(df_clean)} rows | Noisy: {len(df_noisy)} rows")
print()
print("Class distribution (clean):")
print(df_clean['User_Type'].value_counts().to_string())
print()

print("STEP 3 — Running algorithms...")
print()
res_clean = evaluate(df_clean, "Clean — no noise")
res_noisy = evaluate(df_noisy, "Noisy — with unknown data")

# =====================================================
# STEP 5 — Save trained models (clean dataset)
# =====================================================
print("STEP 4 — Saving trained models...")
knn_final = KNeighborsClassifier(n_neighbors=5)
nb_final  = GaussianNB()
knn_final.fit(df_clean[feature_cols], df_clean['User_Type'])
nb_final.fit(df_clean[feature_cols],  df_clean['User_Type'])
joblib.dump(knn_final, 'model_knn_v3.pkl')
joblib.dump(nb_final,  'model_nb_v3.pkl')
print("Saved: model_knn_v3.pkl  model_nb_v3.pkl")
print()

# =====================================================
# STEP 6 — Save to Excel
# =====================================================
print("STEP 5 — Saving Excel files...")

def save_excel(df, results, filename):
    results_df = pd.DataFrame({
        'Algorithm':            ['KNN (k=5)', 'Naive Bayes'],
        '5-Fold CV (%)':        [results['knn_cv'],    results['nb_cv']],
        '80/20 Fixed (%)':      [results['knn_fixed'], results['nb_fixed']],
        '80/20 Random Avg (%)': [results['knn_rand'],  results['nb_rand']],
    })
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Dataset', index=False)
        results_df.to_excel(writer, sheet_name='Results', index=False)
    print(f"Saved: {filename}")

save_excel(df_clean, res_clean, 'Synthetic_Dataset_v3_Clean.xlsx')
save_excel(df_noisy, res_noisy, 'Synthetic_Dataset_v3_Noisy.xlsx')

print()
print("DONE!")
