import streamlit as st
import os
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from pycaret.regression import predict_model
from pycaret.regression import load_model

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Konfiguracja Langfuse - opcjonalna
langfuse_public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
langfuse_secret_key = os.getenv("LANGFUSE_SECRET_KEY")
langfuse_host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# Sprawdź czy Langfuse jest dostępne i skonfigurowane
langfuse_enabled = False
if langfuse_public_key and langfuse_secret_key:
    try:
        from langfuse.openai import openai
        import os
        
        # Ustaw zmienne środowiskowe dla Langfuse
        os.environ["LANGFUSE_PUBLIC_KEY"] = langfuse_public_key
        os.environ["LANGFUSE_SECRET_KEY"] = langfuse_secret_key
        os.environ["LANGFUSE_HOST"] = langfuse_host
        
        # Client OpenAI z automatycznym śledzeniem Langfuse
        client = openai.OpenAI(
            api_key=openai_api_key,
        )
        langfuse_enabled = True
        print("✅ Langfuse tracking enabled")
    except ImportError:
        # Fallback do standardowego OpenAI
        client = OpenAI(api_key=openai_api_key)
        print("⚠️ Langfuse not available, using standard OpenAI")
else:
    # Brak konfiguracji Langfuse
    client = OpenAI(api_key=openai_api_key)
    print("ℹ️ Langfuse not configured")

MODEL = load_model('halfmarathon_model')

st.title("🏃 Predykcja czasu półmaratonu")

st.write("Na podstawie Twoich danych przewidzimy czas ukończenia półmaratonu (21.1 km)")

# Custom CSS dla stonowanych kolorów przycisków
st.markdown("""
<style>
    /* Główne przyciski primary */
    .stButton > button[kind="primary"] {
        background-color: #1e3a5f;
        color: white;
        border: none;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #2c5282;
        border: none;
    }
    .stButton > button[kind="primary"]:active {
        background-color: #1a2f4d;
        border: none;
    }
    
    /* Zwykłe przyciski */
    .stButton > button {
        background-color: #4a5568;
        color: white;
        border: none;
    }
    .stButton > button:hover {
        background-color: #5a6778;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["💬 Opisz się tekstem", "✍️ Wprowadź dane ręcznie", "📊 Opis modelu"])

def get_response(prompt, model="gpt-4o-mini"):
    """
    Wydobywa z tekstu informacje o biegaczu i zwraca jako JSON.
    
    Args:
        prompt: Tekst zawierający informacje o biegaczu
        model: Model OpenAI do użycia
    
    Returns:
        dict: Słownik z kluczami: wiek, plec, czas_5, czy_klub
    """
    # Ustaw dodatkowe tagi dla Langfuse (jeśli jest włączone)
    if langfuse_enabled:
        import uuid
        session_id = st.session_state.get('session_id', str(uuid.uuid4()))
        if 'session_id' not in st.session_state:
            st.session_state['session_id'] = session_id
        
        os.environ["LANGFUSE_SESSION_ID"] = session_id
        os.environ["LANGFUSE_USER_ID"] = "streamlit_user"
        os.environ["LANGFUSE_TAGS"] = "extraction,halfmarathon,od_zera_do_ai"
    
    system_prompt = """Jesteś asystentem wydobywającym informacje o biegaczach z tekstu.
Twoim zadaniem jest wydobyć następujące informacje:
- wiek: liczba całkowita (int)
- plec: 1 dla mężczyzny, 0 dla kobiety
- czas_5: czas biegu na 5 km przeliczony na sekundy (int)
- czy_klub: 1 jeśli osoba należy do klubu biegowego, 0 jeśli nie

Zwróć TYLKO poprawny JSON z tymi czterema polami.
Jeśli jakiejś informacji nie ma w tekście, użyj wartości null.

Przykład formatu czasu:
- "25 minut" -> 1500 sekund
- "25:30" -> 1530 sekund
- "25 minut 30 sekund" -> 1530 sekund

Przykład odpowiedzi:
{"wiek": 35, "plec": 1, "czas_5": 1500, "czy_klub": 1}"""

    # Wywołanie OpenAI API
    # Jeśli Langfuse jest włączone przez langfuse.openai, automatycznie śledzi wywołania
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"}
    )
    
    # Parsuj JSON i zwróć jako słownik
    result = json.loads(response.choices[0].message.content)
    return result

with tab1:
    st.write("### 📝 Opisz się!")
    st.write("""
    Napisz kilka zdań o sobie jako biegaczu. Uwzględnij:
    - Swój **wiek**
    - **Płeć** (mężczyzna/kobieta)
    - Twój **czas biegu na 5 km** (np. "25 minut", "27:30", "30 minut 15 sekund")
    - Czy należysz do **klubu biegowego**
    
    *Przykład: "Jestem mężczyzną, mam 35 lat, pięć kilometrów przebiegam w 25 minut i należę do klubu biegowego."*
    """)
    
    user_text = st.text_area(
        "Twój opis:",
        placeholder="Wpisz tutaj swój opis...",
        height=150,
        max_chars=300
    )
    
    # Licznik znaków
    chars_left = 300 - len(user_text)
    if chars_left < 50:
        st.caption(f"Pozostało znaków: {chars_left}")
    else:
        st.caption(f"Pozostało znaków: {chars_left}")
    
    # Przechowujemy wczytane dane w session_state
    if 'extracted_data' not in st.session_state:
        st.session_state.extracted_data = None
    
    if 'show_prediction' not in st.session_state:
        st.session_state.show_prediction = False
    
    # Przycisk wczytaj dane - pełna szerokość
    if st.button("🔍 Wczytaj dane", use_container_width=True, type="primary"):
        if user_text.strip():
            with st.spinner("Analizuję Twój opis..."):
                try:
                    dane = get_response(user_text)
                    st.session_state.extracted_data = dane
                    st.session_state.show_prediction = False  # Reset predykcji
                    st.success("✅ Dane wczytane pomyślnie!")
                except Exception as e:
                    st.error(f"❌ Błąd podczas przetwarzania: {e}")
                    st.session_state.extracted_data = None
        else:
            st.warning("⚠️ Proszę wpisać opis!")
    
    # Wyświetl wczytane dane w metrykach
    if st.session_state.extracted_data:
        dane = st.session_state.extracted_data
        
        # Sprawdź czy wszystkie dane są dostępne
        all_data_present = all(dane.get(k) is not None for k in ['wiek', 'plec', 'czas_5', 'czy_klub'])
        
        if all_data_present:
            st.write("---")
            st.write("### 📊 Wydobyte informacje:")
            
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            
            with col_m1:
                wiek = dane.get('wiek', 'N/A')
                st.metric("Wiek", f"{wiek} lat" if wiek != 'N/A' else 'N/A')
            
            with col_m2:
                plec = dane.get('plec')
                plec_text = "Mężczyzna" if plec == 1 else "Kobieta" if plec == 0 else "N/A"
                st.metric("Płeć", plec_text)
            
            with col_m3:
                czas_5_sek = dane.get('czas_5')
                if czas_5_sek:
                    minuty = czas_5_sek // 60
                    sekundy = czas_5_sek % 60
                    czas_text = f"{minuty}:{sekundy:02d}"
                else:
                    czas_text = "N/A"
                st.metric("Czas 5km", czas_text)
            
            with col_m4:
                czy_klub = dane.get('czy_klub')
                klub_text = "Tak" if czy_klub == 1 else "Nie" if czy_klub == 0 else "N/A"
                st.metric("Klub biegowy", klub_text)
            
            st.write("---")
            
            # Przycisk Estymator pojawia się dopiero tutaj
            if st.button("🎯 Estymator - Oblicz przewidywany czas", use_container_width=True, type="primary"):
                with st.spinner("Obliczam przewidywany czas półmaratonu..."):
                    try:
                        # Przygotuj dane dla modelu
                        plec_model = "M" if dane['plec'] == 1 else "K"
                        dane_testowe = pd.DataFrame({
                            'plec': [plec_model],
                            'wiek': [dane['wiek']],
                            'czy_klub': [dane['czy_klub']],
                            'czas_5': [dane['czas_5']]
                        })
                        
                        # Przewiduj
                        wynik = predict_model(MODEL, data=dane_testowe)
                        seconds = int(round(wynik['prediction_label'].iloc[0]))
                        st.session_state.show_prediction = True
                        st.session_state.prediction_result = seconds
                    except Exception as e:
                        st.error(f"❌ Błąd podczas predykcji: {e}")
                        st.session_state.show_prediction = False
            
        else:
            st.warning("⚠️ Nie udało się wydobyć wszystkich danych z Twojego opisu.")
            st.info("""
            **Brakujące informacje:**
            - Wiek: {}
            - Płeć: {}
            - Czas 5km: {}
            - Klub biegowy: {}
            
            Możesz spróbować ponownie lub przejść do zakładki **'✍️ Wprowadź dane ręcznie'** i wpisać dane samodzielnie.
            """.format(
                "❌" if dane.get('wiek') is None else "✅",
                "❌" if dane.get('plec') is None else "✅",
                "❌" if dane.get('czas_5') is None else "✅",
                "❌" if dane.get('czy_klub') is None else "✅"
            ))
    
    # Wyświetl wynik predykcji na samym dole
    if st.session_state.show_prediction and 'prediction_result' in st.session_state:
        seconds = st.session_state.prediction_result
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60
        
        st.write("---")
        st.write("### 🏃 Twój przewidywany czas półmaratonu:")
        st.success(f"## ⏱️ {hours:01d}:{minutes:02d}:{secs:02d}")
        
        # Dodatkowe informacje
        dane = st.session_state.extracted_data
        st.info(f"""
        **Szczegóły predykcji:**
        - Płeć: {'Mężczyzna' if dane['plec'] == 1 else 'Kobieta'}
        - Wiek: {dane['wiek']} lat
        - Czas 5 km: {dane['czas_5'] // 60}:{dane['czas_5'] % 60:02d}
        - Klub biegowy: {'Tak' if dane['czy_klub'] == 1 else 'Nie'}
        """)

with tab2:
    st.write("### ✍️ Wprowadź dane ręcznie")
    st.write("Wypełnij poniższe pola, aby uzyskać przewidywany czas półmaratonu.")
    
    col_input1, col_input2 = st.columns(2)
    
    with col_input1:
        plec = st.selectbox("Płeć", ["M", "K"], help="Wybierz swoją płeć")
        wiek = st.number_input("Wiek", min_value=1, max_value=100, value=30, help="Podaj swój wiek w latach")
    
    with col_input2:
        czy_klub_str = st.selectbox("Czy należysz do klubu biegowego?", ["Tak", "Nie"])
        czy_klub = 1 if czy_klub_str == "Tak" else 0
    
    st.write("**Twój czas biegu na 5 km:**")
    col_time1, col_time2 = st.columns(2)
    
    with col_time1:
        minuta_5 = st.number_input("Minuty", min_value=0, max_value=59, value=20, step=1)
    
    with col_time2:
        sekunda_5 = st.number_input("Sekundy", min_value=0, max_value=59, value=0, step=1)
    
    czas_5 = int(minuta_5) * 60 + int(sekunda_5)
    
    # Pokaż aktualny czas 5km
    st.caption(f"Twój czas na 5 km: {int(minuta_5)}:{int(sekunda_5):02d} ({czas_5} sekund)")
    
    st.write("---")
    
    if st.button("🎯 Przewiduj czas", use_container_width=True, type="primary"):
        # Walidacja danych
        if czas_5 == 0:
            st.error("⚠️ Czas na 5 km nie może wynosić 0 sekund. Proszę wprowadzić poprawny czas.")
        elif czas_5 < 600:  # mniej niż 10 minut
            st.warning("⚠️ Czas na 5 km wydaje się bardzo szybki. Czy na pewno jest poprawny?")
        elif czas_5 > 3600:  # więcej niż 60 minut
            st.warning("⚠️ Czas na 5 km wydaje się bardzo wolny. Czy na pewno jest poprawny?")
        
        # Wykonaj predykcję
        with st.spinner("Obliczam przewidywany czas półmaratonu..."):
            try:
                dane_testowe = pd.DataFrame({
                    'plec': [plec],
                    'wiek': [wiek],
                    'czy_klub': [czy_klub],
                    'czas_5': [czas_5]
                })
                
                wynik = predict_model(MODEL, data=dane_testowe)
                seconds = int(round(wynik['prediction_label'].iloc[0]))
                
                # Formatuj czas
                hours = seconds // 3600
                minutes = (seconds % 3600) // 60
                secs = seconds % 60
                
                st.write("---")
                st.write("### 🏃 Twój przewidywany czas półmaratonu:")
                st.success(f"## ⏱️ {hours:01d}:{minutes:02d}:{secs:02d}")
                
                # Dodatkowe informacje
                st.info(f"""
                **Szczegóły predykcji:**
                - Płeć: {'Mężczyzna' if plec == 'M' else 'Kobieta'}
                - Wiek: {wiek} lat
                - Czas 5 km: {int(minuta_5)}:{int(sekunda_5):02d}
                - Klub biegowy: {'Tak' if czy_klub == 1 else 'Nie'}
                """)
                
            except Exception as e:
                st.error(f"❌ Błąd podczas predykcji: {e}")
                st.error("Sprawdź czy model został poprawnie załadowany i dane są prawidłowe.")

with tab3:
    st.write("### 📊 Opis modelu predykcyjnego")
    st.write("Model został wytrenowany na danych zawodników półmaratonu Wrocław z lat 2022-2024.")
    
    st.write("---")
    
    # Sekcja 1: Informacje o modelu
    st.write("#### 🤖 Informacje o modelu")
    st.info("""
    **Typ modelu:** Gradient Boosting Regressor
    
    **Cechy wejściowe (features):**
    - Płeć (M/K)
    - Wiek (lata)
    - Czas na 5 km (sekundy)
    - Przynależność do klubu biegowego (tak/nie)
    
    **Zmienna docelowa (target):**
    - Czas ukończenia półmaratonu (21.1 km) w sekundach
    
    **Parametry modelu:**
    - learning_rate: 0.05
    - n_estimators: 110
    - max_features: 1.0
    - min_samples_split: 5
    - min_samples_leaf: 2
    - subsample: 0.4
    - min_impurity_decrease: 0.2
    """)
    
    st.write("---")
    
    # Sekcja 2: Proces eksperymentów
    st.write("#### 🔬 Proces eksperymentów i tuningu")
    
    st.write("**Eksperyment 1: Trening na danych 2023-2024**")
    st.write("Pierwsza próba treningu modelu na danych z lat 2023 i 2024:")
    
    df_exp1 = pd.DataFrame({
        'Model': ['Gradient Boosting Regressor'],
        'MAE': [286.99],
        'MSE': [150754.62],
        'RMSE': [387.79],
        'R²': [0.8736],
        'RMSLE': [0.0502],
        'MAPE': [0.0380]
    })
    st.dataframe(df_exp1, use_container_width=True)
    
    st.write("**Walidacja na danych z 2022 roku:**")
    st.write("Po sprawdzeniu modelu na danych z 2022 roku (nieznanych podczas treningu):")
    
    df_exp2 = pd.DataFrame({
        'Model': ['Gradient Boosting Regressor'],
        'MAE': [382.18],
        'MSE': [285549.89],
        'RMSE': [534.37],
        'R²': [0.8281],
        'RMSLE': [0.0658],
        'MAPE': [0.0478]
    })
    st.dataframe(df_exp2, use_container_width=True)
    
    st.write("**Po usunięciu outliers z danych 2022:**")
    df_exp3 = pd.DataFrame({
        'Model': ['Gradient Boosting Regressor'],
        'MAE': [345.84],
        'MSE': [210704.32],
        'RMSE': [459.03],
        'R²': [0.7028],
        'RMSLE': [0.0602],
        'MAPE': [0.0449]
    })
    st.dataframe(df_exp3, use_container_width=True)
    
    st.write("---")
    
    st.write("**Eksperyment 2: Trening na połączonych danych z 3 lat (2022-2024)**")
    st.write("""
    Ze względu na różnice w wynikach, zdecydowano się na połączenie danych z wszystkich trzech lat.
    Liczba rekordów po oczyszczeniu:
    - 2022: 7,765 zawodników
    - 2023: 8,950 zawodników
    - 2024: 13,007 zawodników
    - **Łącznie: 29,722 zawodników**
    
    Przetwarzanie danych:
    - Usunięto rekordy z brakującymi wartościami dla czas_5
    - Usunięto outliersy (Q1 i Q99 dla wszystkich zmiennych)
    - Podział na zbiór treningowy i testowy
    """)
    
    st.write("**Wyniki przed tuningiem:**")
    df_exp4 = pd.DataFrame({
        'Model': ['Gradient Boosting Regressor'],
        'MAE': [313.26],
        'MSE': [174904.21],
        'RMSE': [418.07],
        'R²': [0.8612],
        'RMSLE': [0.0537],
        'MAPE': [0.0411]
    })
    st.dataframe(df_exp4, use_container_width=True)
    
    st.write("---")
    
    st.write("**Proces tuningu hiperparametrów:**")
    st.write("""
    Przeprowadzono szereg eksperymentów z tuningiem:
    1. **Tuning 1 (RMSE):** optuna, n_iter=1000, fold=5, early_stopping=50 → brak poprawy
    2. **Tuning 2 (R²):** optuna, n_iter=1000, fold=5, early_stopping=50 → brak poprawy
    3. **Tuning 3 (RMSE):** optuna, n_iter=2000, fold=10, early_stopping=100 → brak poprawy
    4. **Tuning 4 (RMSE):** random search, n_iter=1000, fold=10 → **nieznaczna poprawa**
    """)
    
    st.write("**Wyniki po tuningu (cross-validation):**")
    df_tuned = pd.DataFrame({
        'Metryka': ['MAE', 'MSE', 'RMSE', 'R²', 'RMSLE', 'MAPE'],
        'Średnia': [313.54, 174891.71, 418.05, 0.8612, 0.0537, 0.0412]
    })
    st.dataframe(df_tuned, use_container_width=True)
    
    st.write("---")
    
    # Sekcja 3: Finalne metryki
    st.write("#### 📈 Finalne metryki modelu")
    
    st.write("**Wyniki na zbiorze testowym (dane nieznane podczas treningu):**")
    
    col_m1, col_m2, col_m3 = st.columns(3)
    
    with col_m1:
        st.metric(
            label="R² Score",
            value="0.8436",
            help="Współczynnik determinacji - model wyjaśnia 84.36% wariancji czasu półmaratonu"
        )
    
    with col_m2:
        st.metric(
            label="MAE",
            value="323.87 sek",
            help="Mean Absolute Error - średni błąd bezwzględny (~5.4 minuty)"
        )
    
    with col_m3:
        st.metric(
            label="RMSE",
            value="436.32 sek",
            help="Root Mean Square Error - pierwiastek ze średniego błędu kwadratowego (~7.3 minuty)"
        )
    
    col_m4, col_m5, col_m6 = st.columns(3)
    
    with col_m4:
        st.metric(
            label="RMSLE",
            value="0.0563",
            help="Root Mean Squared Logarithmic Error"
        )
    
    with col_m5:
        st.metric(
            label="MAPE",
            value="4.26%",
            help="Mean Absolute Percentage Error - średni błąd procentowy"
        )
    
    with col_m6:
        st.metric(
            label="MSE",
            value="190373.39",
            help="Mean Squared Error"
        )
    
    st.write("---")
    
    # Sekcja 4: Feature importance
    st.write("#### 🎯 Znaczenie cech (Feature Importance)")
    st.success("""
    **Kluczowe odkrycie:**
    
    Analiza wykazała, że **czas_5 (czas biegu na 5 km)** ma dominujący wpływ na predykcję czasu półmaratonu.
    Pozostałe cechy (płeć, wiek, przynależność do klubu) mają znacznie mniejszy wpływ na wynik.
    
    To potwierdza intuicję sportową - najlepszym predyktorem czasu na dłuższym dystansie jest
    wydolność na krótszym dystansie.
    """)
    
    st.write("---")
    
    # Sekcja 5: Wnioski
    st.write("#### 💡 Wnioski i interpretacja")
    st.write("""
    **Mocne strony modelu:**
    - Wysoki współczynnik R² (0.8436) wskazuje na dobrą zdolność predykcyjną
    - Średni błąd około 5.4 minuty (MAE) jest akceptowalny dla predykcji sportowych
    - Model jest prosty i interpretowalny
    - Trening na danych z 3 lat zapewnia większą stabilność
    
    **Ograniczenia:**
    - Model działa najlepiej dla zawodników o podobnych charakterystykach do danych treningowych
    - Ekstremalne wartości (bardzo szybcy lub bardzo wolni biegacze) mogą być mniej dokładnie przewidywane
    - Dane pochodzą tylko z jednego półmaratonu (Wrocław), co może ograniczać generalizację
    - Tuning hiperparametrów nie przyniósł znaczącej poprawy, co sugeruje, że model osiągnął plateau
    
    **Zastosowanie praktyczne:**
    - Model może służyć jako narzędzie do planowania tempa biegu
    - Pomaga zawodnikom w realistycznym szacowaniu swoich możliwości
    - Może być używany przez trenerów do monitorowania postępów zawodników
    """)
    
    st.write("---")
    
    # Sekcja 6: Repozytorium
    st.write("#### 🔗 Kod źródłowy i dokumentacja")
    st.info("""
    **Repozytorium GitHub:**
    
    Pełny kod projektu, notebook z analizą EDA i pipeline ML dostępny jest na:
    
    [https://github.com/shivihs/halfmarathon_estimator.git](https://github.com/shivihs/halfmarathon_estimator.git)
    
    Repozytorium zawiera:
    - Notebook Jupyter z pełną analizą eksploracyjną (EDA)
    - Pipeline uczenia maszynowego (ML)
    - Kod aplikacji Streamlit
    - Zapisany model (halfmarathon_model.pkl)
    - Dokumentację projektu
    """)

# Stopka z informacją o autorze
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; padding: 20px 0; font-size: 14px;'>
    <p>Autor: <strong><a href="https://damiansiwicki.pl" target="_blank" style="color: #1e3a5f; text-decoration: none;">Damian Siwicki</a></strong></p>
    <p>Kurs: <strong>Od zera do AI</strong></p>
</div>
""", unsafe_allow_html=True)