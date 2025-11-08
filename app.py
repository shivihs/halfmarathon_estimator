import streamlit as st
import os
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from pycaret.regression import predict_model
from pycaret.regression import load_model
from langfuse import Langfuse

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Konfiguracja Langfuse
langfuse_public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
langfuse_secret_key = os.getenv("LANGFUSE_SECRET_KEY")
langfuse_host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# Inicjalizacja Langfuse client
langfuse = Langfuse(
    public_key=langfuse_public_key,
    secret_key=langfuse_secret_key,
    host=langfuse_host
)

# Client OpenAI
client = OpenAI(api_key=openai_api_key)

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

    # Tworzenie trace w Langfuse
    trace = langfuse.trace(
        name="extract_runner_info",
        user_id="streamlit_user",
        metadata={
            "model": model,
            "task": "extract_runner_data"
        },
        tags=["openai", "extraction", "halfmarathon"]
    )
    
    # Tworzenie generation (wywołanie OpenAI)
    generation = trace.generation(
        name="openai_chat_completion",
        model=model,
        model_parameters={
            "response_format": {"type": "json_object"}
        },
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
    )
    
    try:
        # Wywołanie OpenAI API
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
        
        # Zaktualizuj generation z wynikiem
        generation.end(
            output=result,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        )
        
        return result
        
    except Exception as e:
        # Zaloguj błąd w Langfuse
        generation.end(
            output=None,
            level="ERROR",
            status_message=str(e)
        )
        raise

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
    **Typ modelu:** [DO UZUPEŁNIENIA]
    
    **Cechy wejściowe (features):**
    - Płeć (M/K)
    - Wiek (lata)
    - Czas na 5 km (sekundy)
    - Przynależność do klubu biegowego (tak/nie)
    
    **Zmienna docelowa (target):**
    - Czas ukończenia półmaratonu (21.1 km) w sekundach
    """)
    
    st.write("---")
    
    # Sekcja 2: Metryki modelu
    st.write("#### 📈 Metryki wydajności modelu")
    
    col_m1, col_m2, col_m3 = st.columns(3)
    
    with col_m1:
        st.metric(
            label="R² Score",
            value="[DO UZUPEŁNIENIA]",
            help="Współczynnik determinacji - jak dobrze model wyjaśnia wariancję"
        )
    
    with col_m2:
        st.metric(
            label="MAE",
            value="[DO UZUPEŁNIENIA]",
            help="Mean Absolute Error - średni błąd bezwzględny"
        )
    
    with col_m3:
        st.metric(
            label="RMSE",
            value="[DO UZUPEŁNIENIA]",
            help="Root Mean Square Error - pierwiastek ze średniego błędu kwadratowego"
        )
    
    st.write("---")
    
    # Sekcja 3: Dane treningowe
    st.write("#### 📚 Dane treningowe")
    st.write("""
    **Źródło danych:**
    - Półmaraton Wrocław 2022
    - Półmaraton Wrocław 2023
    - Półmaraton Wrocław 2024
    
    **Liczba zawodników:** [DO UZUPEŁNIENIA]
    
    **Przetwarzanie danych:**
    - Usunięto wartości brakujące
    - Usunięto outliersy (ekstremalne wartości Q1 i Q99)
    - Przygotowano dane do treningu modelu
    """)
    
    st.write("---")
    
    # Sekcja 4: Wykresy i wizualizacje
    st.write("#### 📉 Wizualizacje")
    st.info("Tutaj można dodać wykresy prezentujące wydajność modelu, takie jak:")
    st.write("""
    - Wykres residuals (błędy predykcji)
    - Feature importance (ważność cech)
    - Porównanie wartości rzeczywistych vs predykcja
    - Dystrybucja błędów
    """)
    
    st.write("---")
    
    # Sekcja 5: Wnioski
    st.write("#### 💡 Wnioski i interpretacja")
    st.success("""
    **[Miejsce na wnioski po wyborze modelu]**
    
    Tutaj dodaj:
    - Jakie cechy najbardziej wpływają na czas biegu
    - Jak dokładny jest model
    - Dla jakich zawodników model działa najlepiej
    - Ograniczenia i zastrzeżenia
    """)

# Stopka z informacją o autorze
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; padding: 20px 0; font-size: 14px;'>
    <p>Autor: <strong>Damian Siwicki</strong></p>
    <p>Kurs: <strong>Od zera do AI</strong></p>
</div>
""", unsafe_allow_html=True)