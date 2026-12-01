import pickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def extract_title_features(titles: pd.Series) -> pd.DataFrame:
    s = titles.fillna('').astype(str)
    longest_word = s.apply(lambda t: max([len(w) for w in t.split()], default=0))
    return pd.DataFrame({
        'char_len': s.str.len(),
        'word_count': s.str.split().str.len(),
        'digit_count': s.str.count(r'\d'),
        'special_count': s.str.count(r'[^a-zA-Z0-9\s]'),
        'upper_count': s.str.count(r'[A-Z]'),
        'longest_word_len': longest_word,
    }, index=titles.index)


def load_and_clean_data(csv_path: str = 'products.csv') -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    title_col = 'Product Title' if 'Product Title' in df.columns else df.columns[1]
    target_col = 'Category Label' if 'Category Label' in df.columns else df.columns[-1]

    df = df.dropna(subset=[title_col, target_col]).copy()
    df[title_col] = df[title_col].astype(str).str.strip()
    df[target_col] = df[target_col].astype(str).str.strip()
    df = df[df[title_col] != ''].reset_index(drop=True)

    vc = df[target_col].value_counts()
    valid_cats = vc[vc >= 2].index
    df = df[df[target_col].isin(valid_cats)].reset_index(drop=True)

    return df.rename(columns={title_col: 'Product Title', target_col: 'Category Label'})


def main():
    df = load_and_clean_data('products.csv')
    print(f"Ucitan i ociscen skup: {len(df)} redova, {df['Category Label'].nunique()} kategorija.")

    X_title = df['Product Title']
    X_extra = extract_title_features(X_title)
    y = df['Category Label']

    X_title_train, X_title_test, X_extra_train, X_extra_test, y_train, y_test = train_test_split(
        X_title, X_extra, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    X_tfidf_train = vectorizer.fit_transform(X_title_train)
    X_tfidf_test = vectorizer.transform(X_title_test)

    scaler = StandardScaler()
    X_extra_train_scaled = csr_matrix(scaler.fit_transform(X_extra_train))
    X_extra_test_scaled = csr_matrix(scaler.transform(X_extra_test))

    X_comb_train = hstack([X_tfidf_train, X_extra_train_scaled])
    X_comb_test = hstack([X_tfidf_test, X_extra_test_scaled])

    svc_tfidf = LinearSVC(random_state=42)
    svc_tfidf.fit(X_tfidf_train, y_train)
    pred_tfidf = svc_tfidf.predict(X_tfidf_test)
    acc_tfidf = accuracy_score(y_test, pred_tfidf)

    svc_comb = LinearSVC(random_state=42)
    svc_comb.fit(X_comb_train, y_train)
    pred_comb = svc_comb.predict(X_comb_test)
    acc_comb = accuracy_score(y_test, pred_comb)

    print(f"LinearSVC (samo TF-IDF) tacnost:                 {acc_tfidf:.4f}")
    print(f"LinearSVC (TF-IDF + karakteristike) tacnost:     {acc_comb:.4f}")

    use_extra = acc_comb >= acc_tfidf
    X_tr = X_comb_train if use_extra else X_tfidf_train
    X_te = X_comb_test if use_extra else X_tfidf_test

    candidates = {
        'LinearSVC': LinearSVC(random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'MultinomialNB': MultinomialNB() if not use_extra else None,
    }
    candidates = {k: v for k, v in candidates.items() if v is not None}

    best_name = None
    best_model = None
    best_acc = -1.0
    best_preds = None

    for name, clf in candidates.items():
        clf.fit(X_tr, y_train)
        preds = clf.predict(X_te)
        acc = accuracy_score(y_test, preds)
        print(f"Model {name}: tacnost = {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_model = clf
            best_preds = preds

    print(f"\nIzabran najbolji model: {best_name} (tacnost: {best_acc:.4f})")
    print("\nKlasifikacioni izvjestaj:")
    print(classification_report(y_test, best_preds, zero_division=0))

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, best_preds, labels=labels)
    print(f"Matrica zabune dimenzija: {cm.shape}")

    bundle = {
        'model': best_model,
        'model_name': best_name,
        'vectorizer': vectorizer,
        'scaler': scaler if use_extra else None,
        'use_extra': use_extra,
    }
    with open('product_category_model.pkl', 'wb') as f:
        pickle.dump(bundle, f)

    print("Sacuvan model u: product_category_model.pkl")


if __name__ == '__main__':
    main()
