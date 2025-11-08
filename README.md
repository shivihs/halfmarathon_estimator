# 🏃 Predykcja czasu półmaratonu - Half Marathon Estimator

Aplikacja webowa do przewidywania czasu ukończenia półmaratonu (21.1 km) na podstawie danych zawodnika, wykorzystująca model uczenia maszynowego wytrenowany na danych z Półmaratonu Wrocławskiego z lat 2022-2024.

- Digital Ocean: [@link_do_aplikacji](https://sea-lion-app-dt9u4.ondigitalocean.app/)


## 📋 Opis projektu

Projekt powstał w ramach kursu **"Od zera do AI"** i ma na celu stworzenie praktycznego narzędzia dla biegaczy, które pomoże im oszacować przewidywany czas ukończenia półmaratonu na podstawie ich aktualnej formy i charakterystyk.

### Główne funkcjonalności

- **Predykcja czasu półmaratonu** na podstawie:
  - Płci (M/K)
  - Wieku
  - Czasu biegu na 5 km
  - Przynależności do klubu biegowego

- **Dwa tryby wprowadzania danych:**
  - 💬 **Opis tekstowy** - użytkownik opisuje się tekstem, a model LLM (GPT-4o-mini) automatycznie wydobywa potrzebne informacje
  - ✍️ **Wprowadzanie ręczne** - użytkownik wypełnia formularz z konkretnymi danymi

- **Szczegółowy opis modelu** - pełna dokumentacja procesu treningu, eksperymentów i finalnych metryk

## 🚀 Demo

Aplikacja dostępna jest jako aplikacja Streamlit, którą można uruchomić lokalnie.

## 🛠️ Technologie

- **Python 3.11+**
- **Streamlit** - framework do tworzenia aplikacji webowych
- **PyCaret** - biblioteka do automatyzacji pipeline'u ML
- **OpenAI API** - do ekstrakcji danych z tekstu użytkownika
- **Langfuse** - monitoring i tracking wywołań LLM
- **scikit-learn** - biblioteka do uczenia maszynowego
- **pandas** - przetwarzanie danych
- **boto3** - integracja z AWS S3 (Digital Ocean Spaces)

## 📊 Model ML

### Typ modelu
**Gradient Boosting Regressor** z następującymi parametrami:
- `learning_rate`: 0.05
- `n_estimators`: 110
- `max_features`: 1.0
- `min_samples_split`: 5
- `min_samples_leaf`: 2
- `subsample`: 0.4
- `min_impurity_decrease`: 0.2

### Dane treningowe

Model został wytrenowany na danych z **Półmaratonu Wrocławskiego** z lat 2022-2024:
- **2022**: 7,765 zawodników
- **2023**: 8,950 zawodników
- **2024**: 13,007 zawodników
- **Łącznie**: 29,722 zawodników (po oczyszczeniu danych)

### Proces treningu

1. **Eksperyment 1**: Trening na danych 2023-2024
   - Wyniki na zbiorze treningowym: R² = 0.8736, RMSE = 387.79 sek
   - Walidacja na danych 2022: R² = 0.8281, RMSE = 534.37 sek
   - Wniosek: Model wymaga większej ilości danych

2. **Eksperyment 2**: Trening na połączonych danych z 3 lat (2022-2024)
   - Usunięto outliersy (Q1 i Q99)
   - Wyniki przed tuningiem: R² = 0.8612, RMSE = 418.07 sek
   - Przeprowadzono szereg eksperymentów z tuningiem hiperparametrów (optuna, random search)
   - Tuning przyniósł jedynie nieznaczną poprawę

### Finalne metryki (zbiór testowy)

| Metryka | Wartość | Opis |
|---------|---------|------|
| **R²** | 0.8436 | Model wyjaśnia 84.36% wariancji czasu półmaratonu |
| **MAE** | 323.87 sek | Średni błąd bezwzględny (~5.4 minuty) |
| **RMSE** | 436.32 sek | Pierwiastek ze średniego błędu kwadratowego (~7.3 minuty) |
| **RMSLE** | 0.0563 | Root Mean Squared Logarithmic Error |
| **MAPE** | 4.26% | Średni błąd procentowy |
| **MSE** | 190,373.39 | Mean Squared Error |

### Feature Importance

Analiza wykazała, że **czas_5 (czas biegu na 5 km)** ma dominujący wpływ na predykcję czasu półmaratonu. Pozostałe cechy (płeć, wiek, przynależność do klubu) mają znacznie mniejszy wpływ na wynik.

To potwierdza intuicję sportową - najlepszym predyktorem czasu na dłuższym dystansie jest wydolność na krótszym dystansie.

## 📁 Struktura projektu

```
halfmarathon_estimator/
├── app.py                                    # Główna aplikacja Streamlit
├── halfmarathon_eda_ml_pipeline.ipynb       # Notebook z EDA i pipeline ML
├── halfmarathon_model.pkl                   # Zapisany model (Pipeline)
├── requirements.txt                          # Zależności projektu
├── .env                                      # Zmienne środowiskowe (nie w repo)
└── README.md                                 # Dokumentacja projektu
```

## 🔧 Instalacja i uruchomienie

### Wymagania wstępne

- Python 3.11+
- pip lub conda
- Konto OpenAI API (dla funkcji ekstrakcji danych z tekstu)
- Konto Langfuse (opcjonalnie, dla monitoringu LLM)

### Kroki instalacji

1. **Sklonuj repozytorium:**
```bash
git clone https://github.com/shivihs/halfmarathon_estimator.git
cd halfmarathon_estimator
```

2. **Utwórz środowisko wirtualne:**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# lub
venv\Scripts\activate  # Windows
```

3. **Zainstaluj zależności:**
```bash
pip install -r requirements.txt
```

4. **Skonfiguruj zmienne środowiskowe:**

Utwórz plik `.env` w głównym katalogu projektu:
```env
OPENAI_API_KEY=your_openai_api_key
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

5. **Uruchom aplikację:**
```bash
streamlit run app.py
```

Aplikacja będzie dostępna pod adresem: `http://localhost:8501`

## 📖 Użytkowanie

### Tryb 1: Opis tekstowy

1. Przejdź do zakładki **"💬 Opisz się tekstem"**
2. Wpisz opis zawierający informacje o sobie, np.:
   > "Jestem mężczyzną, mam 35 lat, pięć kilometrów przebiegam w 25 minut i należę do klubu biegowego."
3. Kliknij **"🔍 Wczytaj dane"**
4. Sprawdź wydobyte informacje
5. Kliknij **"🎯 Estymator - Oblicz przewidywany czas"**

### Tryb 2: Wprowadzanie ręczne

1. Przejdź do zakładki **"✍️ Wprowadź dane ręcznie"**
2. Wypełnij formularz:
   - Wybierz płeć
   - Podaj wiek
   - Wprowadź czas biegu na 5 km (minuty i sekundy)
   - Zaznacz czy należysz do klubu biegowego
3. Kliknij **"🎯 Przewiduj czas"**

### Zakładka: Opis modelu

Zakładka **"📊 Opis modelu"** zawiera:
- Szczegółowe informacje o modelu i jego parametrach
- Pełny opis procesu eksperymentów i tuningu
- Finalne metryki na zbiorze testowym
- Analizę feature importance
- Wnioski i ograniczenia modelu
- Link do repozytorium GitHub

## 🧪 Proces eksperymentów

Szczegółowy opis wszystkich eksperymentów, prób tuningu i wyników znajduje się w:
- Notebooku Jupyter: `halfmarathon_eda_ml_pipeline.ipynb`
- Zakładce "Opis modelu" w aplikacji Streamlit

## 📈 Wnioski

### Mocne strony modelu
- Wysoki współczynnik R² (0.8436) wskazuje na dobrą zdolność predykcyjną
- Średni błąd około 5.4 minuty (MAE) jest akceptowalny dla predykcji sportowych
- Model jest prosty i interpretowalny
- Trening na danych z 3 lat zapewnia większą stabilność

### Ograniczenia
- Model działa najlepiej dla zawodników o podobnych charakterystykach do danych treningowych
- Ekstremalne wartości (bardzo szybcy lub bardzo wolni biegacze) mogą być mniej dokładnie przewidywane
- Dane pochodzą tylko z jednego półmaratonu (Wrocław), co może ograniczać generalizację
- Tuning hiperparametrów nie przyniósł znaczącej poprawy, co sugeruje, że model osiągnął plateau

### Zastosowanie praktyczne
- Model może służyć jako narzędzie do planowania tempa biegu
- Pomaga zawodnikom w realistycznym szacowaniu swoich możliwości
- Może być używany przez trenerów do monitorowania postępów zawodników

## 🤝 Wkład w projekt

Projekt jest otwarty na propozycje ulepszeń. Jeśli chcesz wnieść swój wkład:

1. Fork repozytorium
2. Utwórz branch dla swojej funkcjonalności (`git checkout -b feature/AmazingFeature`)
3. Commit zmian (`git commit -m 'Add some AmazingFeature'`)
4. Push do brancha (`git push origin feature/AmazingFeature`)
5. Otwórz Pull Request

## 📝 Licencja

Projekt stworzony na potrzeby edukacyjne w ramach kursu "Od zera do AI". Dane zawodników Nocnego Półmaratonu Wrocławskiego ze źródeł ogólnodostępnych.

## 👤 Autor

**Damian Siwicki**

- GitHub: [@shivihs](https://github.com/shivihs)


---

**Repozytorium:** [https://github.com/shivihs/halfmarathon_estimator.git](https://github.com/shivihs/halfmarathon_estimator.git)
