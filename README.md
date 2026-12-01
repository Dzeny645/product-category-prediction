# Predikcija kategorije proizvoda na osnovu naslova

Projekat ma?inskog u?enja za automatsku klasifikaciju proizvoda u odgovaraju?u kategoriju (`Category Label`) na osnovu naziva proizvoda (`Product Title`) i dodatnih tekstualnih karakteristika.

## Fajlovi u projektu
- `products.csv` - skup podataka o proizvodima
- `train_model.py` - ?i??enje podataka, in?enjering karakteristika, pore?enje modela, evaluacija i ?uvanje modela u `product_category_model.pkl`
- `predict_category.py` - u?itavanje sa?uvanog modela i interaktivno testiranje unosa naziva proizvoda
- `product_category_evaluation.ipynb` - Jupyter radna sveska sa analizom, metrikama i vizualizacijom matrice zabune
- `product_category_model.pkl` - sa?uvani trenirani model

## Pokretanje i testiranje
1. Treniraj i sa?uvaj model: `python train_model.py`
2. Pokreni interaktivno testiranje: `python predict_category.py`
3. Pokreni Jupyter svesku: `python -m jupyter notebook`
