import pickle
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from train_model import extract_title_features


def load_bundle(pkl_path: str = 'product_category_model.pkl'):
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def predict_title(title: str, bundle: dict) -> str:
    s = pd.Series([str(title).strip()])
    X_tfidf = bundle['vectorizer'].transform(s)
    if bundle.get('use_extra') and bundle.get('scaler') is not None:
        extra_df = extract_title_features(s)
        X_extra = csr_matrix(bundle['scaler'].transform(extra_df))
        X_input = hstack([X_tfidf, X_extra])
    else:
        X_input = X_tfidf
    return bundle['model'].predict(X_input)[0]


def main():
    bundle = load_bundle('product_category_model.pkl')
    print(f"Ucitan model: {bundle['model_name']}")
    print("Unesi naziv proizvoda za predikciju kategorije (ili 'izlaz' za kraj):\n")

    while True:
        user_input = input("Naziv proizvoda: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {'izlaz', 'exit', 'quit', 'q'}:
            print("Kraj testiranja.")
            break
        pred_cat = predict_title(user_input, bundle)
        print(f"Predvidjena kategorija: {pred_cat}\n")


if __name__ == '__main__':
    main()
