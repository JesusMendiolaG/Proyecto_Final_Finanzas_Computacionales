# PROYECTO FINANZAS COMPUTACIONALES

# IMPORTANTE !!!!!!!
# PARA CORRER EL CÓDIGO EN COLAB ES NECESARIO CREAR LAS SECCIONES CORRESPONDIENTES EN COLAB
# EJEMPLO... COPIAR Y PEGAR "CELDA 1" EN UNA SECCIÓN DE COLAB,
# COPIAR Y PEGAR "CELDA 2" EN OTRA SECCIÓN O APARTADO DE CÓDIGO EN COLAB
# Y ASÍ SUCESIVAMENTE CON TODAS LAS CELDAS

#@title 📰 Celda 1: Buscador de Noticias en Tiempo Real (Grounding)
#@markdown Ejecute esta celda para ver noticias en vivo conectadas a Google Search.

import os
from google.colab import userdata
from google import genai
# Importamos los tipos necesarios para configurar la herramienta de búsqueda
from google.genai.types import Tool, GenerateContentConfig, GoogleSearch
from IPython.display import display, Markdown

# --- INICIALIZACIÓN GLOBAL DEL CLIENTE GEMINI ---
print("Inicializando cliente de Gemini...")
gemini_client_global = None
try:
    api_key = userdata.get('GEMINI_API_KEY')
    if not api_key:
        print("⚠️ Clave 'GEMINI_API_KEY' no encontrada en Secretos de Colab.")
    else:
        gemini_client_global = genai.Client(api_key=api_key)
        print("✅ Cliente de Gemini inicializado globalmente.")
except Exception as e:
    print(f"❌ Error al inicializar el cliente de Gemini: {e}")
print("=" * 80)

#______________________________________________________________________________
# BLOQUE 0: BUSCADOR DE NOTICIAS Y TENDENCIAS (CON SEARCH GROUNDING)
#______________________________________________________________________________

if gemini_client_global is None:
    print("❌ No se puede buscar tendencias. El cliente no está inicializado.")
else:
    def obtener_tendencias_de_mercado(cliente_gemini):
        """
        Utiliza Gemini con Google Search Grounding para datos en tiempo real.
        """
        print("📩 Consultando Google Search en tiempo real a través de Gemini...")

        # Prompt optimizado para forzar la búsqueda de datos recientes
        prompt = """
        Actúa como un analista de mercados financieros senior. Necesito un informe de situación ACTUALIZADO al minuto.

        Usa la herramienta de búsqueda de Google para encontrar las noticias de ÚLTIMA HORA de hoy.

        Proporciona dos secciones:
        1. **Noticias de Mercado en Tendencia (HOY):** 5 titulares críticos que están moviendo bolsas (US/EU/Asia) y cripto en las últimas 24 horas. Incluye la hora aproximada si es relevante.
        2. **Tickers Populares Ahora:** 10 activos (acciones/cripto) con alto volumen de búsqueda o movimiento hoy. Formato: `Nombre (TICKER) - Razón breve`.

        Formato de salida: Markdown limpio.
        """

        try:
            # Configuración para activar la búsqueda de Google
            # Esto conecta el modelo a internet.
            configuracion_herramientas = GenerateContentConfig(
                tools=[Tool(google_search=GoogleSearch())],
                response_modalities=["TEXT"]
            )

            # Usamos gemini-2.0-flash (o 1.5-flash) que son rápidos y soportan tools
            response = cliente_gemini.models.generate_content(
                model='gemini-2.0-flash',
                contents=prompt,
                config=configuracion_herramientas
            )

            print("✅ Respuesta recibida (Datos en tiempo real obtenidos).")
            # En el nuevo SDK, a veces la respuesta viene en partes, pero .text suele unirlo
            return response.text

        except Exception as e:
            print(f"❌ Error al buscar en tiempo real: {e}")
            return None

    # --- Ejecutar la función y mostrar ---
    tendencias_texto_md = obtener_tendencias_de_mercado(gemini_client_global)

    if tendencias_texto_md:
        print("\n--- 🔴 INFORME DE MERCADO EN TIEMPO REAL ---")
        display(Markdown(tendencias_texto_md))
        print("---------------------------------------")
        print("💡 Copie los tickers que desee y péguelos en su siguiente celda.")

    print("\n...FIN DEL BUSCADOR DE TENDENCIAS.")
print("=" * 80)

#@title 📊 Celda 2: Ejecución de Modelos de Riesgo
#@markdown ---
#@markdown 1. (Opcional) Pegue los tickers de la Celda 1 en el campo de abajo.
#@markdown 2. Elija el modelo que desea ejecutar.
#@markdown 3. Ejecute esta celda (`Ctrl+Enter` o `▶`).

modelo_a_ejecutar = "1. KNN (Clasificación de Riesgo)" #@param ["1. KNN (Clasificación de Riesgo)", "2. Random Forest (Predicción de Precios)", "3. Red Neuronal (LSTM)", "4. Bot (Gate.io con Random Forest)", "Todos"]

#@markdown ---
#@markdown 🪙 **INGRESO DE ACTIVOS (OPCIONAL)**
#@markdown Ingrese los tickers que desea analizar, separados por comas (ej: `AAPL,MSFT,GOOGL`).
#@markdown Si deja este campo vacío, cada modelo usará sus propios activos de ejemplo.
lista_de_activos_personalizada = "AAPL, GOOGL, MSFT, TSLA, NVDA" #@param {type:"string"}

print(f"✅ Selección guardada: Se ejecutará '{modelo_a_ejecutar}'")
if lista_de_activos_personalizada.strip():
    print(f"✅ Se usarán los activos personalizados: {lista_de_activos_personalizada}")
else:
    print("ℹ️ No se ingresaron activos personalizados. Cada modelo usará sus valores por defecto.")
print("=" * 80)

# Verificar si el cliente de Gemini existe desde la Celda 1
if 'gemini_client_global' not in locals():
    print("❌ ERROR: El cliente de Gemini no fue inicializado. Por favor, ejecute la Celda 1 primero.")
    # Crear un 'None' para evitar que los bloques 1 y 4 fallen
    gemini_client_global = None
elif gemini_client_global is None:
    print("⚠️ ADVERTENCIA: El cliente de Gemini no se inicializó correctamente en la Celda 1 (revise los errores).")


#_______________________________________________________________________________________________________________________________________________________________________________________________________________________
# BLOQUE 1: MODELO KNN
# (Este bloque ha sido MODIFICADO)
#_______________________________________________________________________________________________________________________________________________________________________________________________________________________

if "1. KNN" in modelo_a_ejecutar or "Todos" in modelo_a_ejecutar:
    print("\n\nINICIANDO MODELO 1: KNN (CLASIFICACIÓN DE RIESGO)...")

    # PROYECTO FINAL
    # MODELOS KNN, RANDOM FOREST, REDES NEURONALES
    # CLASIFICACIÓN DE RIESGO DE INVERSIÓN

    # ------------------------------
    # 0. Instalación de Librerías
    # ------------------------------
    #! pip install google-genai yfinance pandas scikit-learn matplotlib

    # ------------------------------
    # 0. Importaciones
    # ------------------------------
    import os
    import yfinance as yf
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from google.colab import drive

    # NUEVAS IMPORTACIONES DE MÉTRICAS
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
    from IPython.display import display, Markdown # Para mostrar la salida de Gemini

    # Las importaciones de genai y userdata ya están en el bloque global
    # import re # re ya está importado globalmente

    # Montar Google Drive
    drive.mount('/content/drive')

    # Definir ruta de la carpeta donde se guardarán los archivos Excel
    carpeta_guardado = '/content/drive/My Drive/ColabFiles'
    if not os.path.exists(carpeta_guardado):
        os.makedirs(carpeta_guardado)

    # --- (NUEVO) UMBRAL MÍNIMO PARA MÉTRICAS ---
    MIN_TICKERS_FOR_METRICS = 5

    # ------------------------------
    # 1. Descarga de Datos Históricos Individualmente
    # ------------------------------

    # --- LÓGICA DE ACTIVOS PERSONALIZADOS ---
    if lista_de_activos_personalizada.strip():
        tickers = [t.strip().upper() for t in lista_de_activos_personalizada.split(',')]
        print(f"Usando tickers personalizados para KNN: {tickers}")
    else:
        tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN'] # Default
        print(f"Usando tickers por defecto para KNN: {tickers}")
    # --- FIN LÓGICA DE ACTIVOS ---

    datos = {}

    for ticker in tickers:
        print(f"Descargando datos para {ticker}...")
        df = yf.download(ticker, start="2020-01-01", end="2023-03-10", auto_adjust=True)

        if df.empty:
            print(f"    -> No se encontraron datos para {ticker}.")
            continue

        if 'Close' in df.columns:
            serie = df['Close']
        else:
            serie = df.iloc[:, 0]

        serie = serie.squeeze()
        serie.name = ticker
        datos[ticker] = serie

    print("Tickers con datos válidos:", list(datos.keys()))
    if not datos:
        print("Error: No se han descargado datos válidos para ningún ticker. Saltando Modelo 1.")
        features = pd.DataFrame()
    else:
        # ------------------------------
        # 2. Creación del DataFrame de Precios
        # ------------------------------
        df_precios = pd.DataFrame(datos)

        # ------------------------------
        # 3. Cálculo de Retornos y Características de Riesgo
        # ------------------------------
        retornos = df_precios.pct_change().dropna()
        rolling_mean = retornos.rolling(window=30).mean()
        rolling_vol = retornos.rolling(window=30).std()
        media_retornos = rolling_mean.mean()
        volatilidad_retornos = rolling_vol.mean()

        features = pd.DataFrame({
            'Media_Retorno': media_retornos,
            'Volatilidad': volatilidad_retornos
        })

    # ------------------------------
    # 4. Definición de Etiquetas de Riesgo
    # ------------------------------
    if not features.empty:
        mediana_vol = features['Volatilidad'].median()
        features['Riesgo'] = features['Volatilidad'].apply(lambda x: 'Alto' if x > mediana_vol else 'Bajo')
    else:
        print("No hay 'features' para definir etiquetas de riesgo.")

    # ------------------------------
    # 5. Entrenamiento del Modelo KNN (MODIFICADO CON UMBRAL)
    # ------------------------------
    accuracy_final = None # Valor por defecto

    if features.empty:
        print("No hay suficientes datos para entrenar el modelo KNN.")

    # --- (NUEVO) Comprobación de umbral ---
    elif len(features) < MIN_TICKERS_FOR_METRICS:
        print("\n--- Métricas de Clasificación Omitidas ---")
        print(f"Se omitió el cálculo de métricas (Accuracy, Matriz de Confusión, etc.).")
        print(f"Se necesitan al menos {MIN_TICKERS_FOR_METRICS} tickers para generar un conjunto de prueba válido. (Proporcionados: {len(features)})")
        print("Se mostrará solo la gráfica de clasificación.")

    else:
        print(f"\nCalculando métricas con {len(features)} tickers...")
        X = features[['Media_Retorno', 'Volatilidad']].values
        y = features['Riesgo'].values
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Ahora podemos usar un split simple porque sabemos que tenemos suficientes datos
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42)

        # k no puede ser mayor que el número de muestras de entrenamiento
        n_vecinos = min(3, len(X_train)) if len(X_train) >= 3 else 1

        knn = KNeighborsClassifier(n_neighbors=n_vecinos)
        knn.fit(X_train, y_train)

        accuracy_final = knn.score(X_test, y_test)
        print(f"Precisión (Accuracy) del modelo KNN: {accuracy_final:.2f}")

        # --- 5.1. MÉTRICAS DE CLASIFICACIÓN DETALLADAS ---
        print("\n--- Métricas de Clasificación Detalladas ---")
        y_pred_knn = knn.predict(X_test)

        cm = confusion_matrix(y_test, y_pred_knn)
        print("Matriz de Confusión:")
        print(cm)

        reporte = classification_report(y_test, y_pred_knn, target_names=le.classes_, zero_division=0)
        print("\nReporte de Clasificación:")
        print(reporte)

        # --- 5.2. INTERPRETACIÓN DE MÉTRICAS ---
        def interpretar_metricas_clasificacion(cliente_gemini, cm, reporte, accuracy_val):
            if cliente_gemini is None:
                print("\n   -> Saltando interpretación de métricas (Cliente Gemini no inicializado).")
                return

            print("\n   -> 📩 Solicitando interpretación de métricas a Gemini...")
            prompt = f"""
            Actúa como un científico de datos explicando métricas a un analista financiero.

            Mis resultados del modelo de clasificación KNN son:
            - Precisión (Accuracy) General: {accuracy_val:.4f}
            - Matriz de Confusión:
              {cm}
            - Reporte de Clasificación:
              {reporte}

            Por favor, interpreta estos resultados en 2-3 párrafos cortos y en lenguaje sencillo.
            Explica qué significa la 'Matriz de Confusión' (diciendo cuántos acertó y cuántos falló) y qué significan 'precision' y 'recall' para las clases 'Alto' y 'Bajo'.
            """
            try:
                response = cliente_gemini.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt
                )
                display(Markdown(response.text))
            except Exception as e:
                print(f"   -> ❌ Error al obtener interpretación de Gemini: {e}")

        interpretar_metricas_clasificacion(gemini_client_global, cm, reporte, accuracy_final)


    # ------------------------------
    # 6. Graficar los Resultados (Dispersión)
    # ------------------------------
    if not features.empty:
        colors = {'Bajo': 'blue', 'Alto': 'red'}
        fig, ax = plt.subplots(figsize=(10, 6))

        for ticker in features.index:
            riesgo = features.loc[ticker, 'Riesgo']
            ax.scatter(features.loc[ticker, 'Media_Retorno'],
                       features.loc[ticker, 'Volatilidad'],
                       color=colors[riesgo],
                       s=100,
                       edgecolor='k',
                       label=riesgo)
            ax.text(features.loc[ticker, 'Media_Retorno'],
                    features.loc[ticker, 'Volatilidad'],
                    ticker,
                    fontsize=12,
                    ha='right',
                    va='bottom')

        handles, labels = ax.get_legend_handles_labels()
        unique_labels = dict(zip(labels, handles))
        ax.legend(unique_labels.values(), unique_labels.keys(), title="Riesgo")

        ax.set_xlabel('Media de Retorno')
        ax.set_ylabel('Volatilidad')
        ax.set_title('Clasificación de Riesgo de los Activos')
        ax.grid(True)
        plt.show()

        # ------------------------------
        # 7. Guardar los DataFrames
        # ------------------------------
        ruta_df_precios = os.path.join(carpeta_guardado, 'df_precios.xlsx')
        ruta_features = os.path.join(carpeta_guardado, 'features.xlsx')
        if not df_precios.empty:
            df_precios.to_excel(ruta_df_precios, index=True)
            print(f"Archivo df_precios.xlsx guardado.")
        if not features.empty:
            features.to_excel(ruta_features, index=True)
            print(f"Archivo features.xlsx guardado.")

    else:
        print("No se generaron gráficos ni archivos Excel (no hay datos).")

    # ------------------------------
    # 8. Agente de IA con Gemini 2.5 Flash
    # ------------------------------

    # 8.1. Asignar Cliente Global de Gemini
    client = gemini_client_global
    if client is None:
        print("\n❌ Cliente de Gemini no inicializado (revisar Celda 1). El Agente de IA se saltará.")
    else:
        print("\n✅ Cliente de Gemini asignado desde la Celda 1.")


    # 8.2. Función para el Agente de Análisis y Gráfica de Pastel (MODIFICADA)
    def analizar_con_gemini(features_df, precision_knn, cliente_gemini):
        if cliente_gemini is None:
            print("Saltando análisis con Gemini. No se pudo inicializar el cliente.")
            return None

        if features_df.empty:
            print("Saltando análisis con Gemini. No hay 'features' para analizar.")
            return None

        conteo_riesgo = features_df['Riesgo'].value_counts().to_dict()

        # (NUEVO) Texto de precisión condicional
        if precision_knn is None:
            precision_texto = "Precisión (Accuracy) del modelo KNN: No calculada (datos insuficientes para la prueba)."
        else:
            precision_texto = f"Precisión (Accuracy) del modelo KNN: {precision_knn:.2f}"


        datos_analisis = f"""
        Resultados del Análisis de Riesgo de Activos (KNN):
        {precision_texto}

        Clasificación de Riesgo de los Tickers (Datos de entrada, no de prueba):
        {features_df[['Media_Retorno', 'Volatilidad', 'Riesgo']].to_markdown(index=True)}

        Conteo de Riesgo para Gráfico de Pastel: {conteo_riesgo}

        Tarea:
        1. Analiza brevemente los resultados (La precisión del modelo y la clasificación de riesgo de los activos de entrada).
        2. Genera el *código Python completo* usando Matplotlib para crear un *gráfico de pastel* que muestre la distribución porcentual de la clasificación de 'Riesgo' (Alto/Bajo) basada en el 'Conteo de Riesgo' ({conteo_riesgo}).
        3. El código generado debe estar contenido *EXCLUSIVAMENTE* dentro de un bloque 'python...' y ser autocontenido para su ejecución directa.
        """

        print("\n📩 Enviando datos a Gemini para análisis y generación de código...")

        try:
            response = cliente_gemini.models.generate_content(
                model='gemini-2.5-flash',
                contents=datos_analisis
            )

            # --- CORRECCIÓN DE FORMATO ---
            print("\n--- Respuesta del Agente de IA (Análisis y Código) ---")
            display(Markdown(response.text)) # <-- USAR DISPLAY
            print("------------------------------------------------------\n")
            # --- FIN DE CORRECCIÓN ---

            codigo_pastel = re.search(r"```python\n(.*?)```", response.text, re.DOTALL)
            if not codigo_pastel:
                codigo_pastel = re.search(r"python\n(.*?)", response.text, re.DOTALL)

            if codigo_pastel:
                print("🎨 Ejecutando código de la gráfica de pastel generado por Gemini...")
                exec(codigo_pastel.group(1))
                print("Gráfico de pastel generado y mostrado.")
            else:
                print("⚠ No se pudo extraer el bloque de código Python para el gráfico de pastel.")

            return response.text

        except Exception as e:
            print(f"❌ Error al generar contenido con Gemini: {e}")
            return None

    # Ejecutar el análisis del agente de IA
    if 'features' in locals() and not features.empty:
        analisis_gemini = analizar_con_gemini(features, accuracy_final, client) # Pasamos el 'accuracy_final'
    else:
        print("Saltando análisis de Gemini porque no se generaron 'features'.")


    print("\n...FIN DEL MODELO 1: KNN.")

#_______________________________________________________________________________________________________________________________________________________________________________________________________________________
# BLOQUE 2: RANDOM FOREST
# (Este bloque ha sido MODIFICADO)
#_______________________________________________________________________________________________________________________________________________________________________________________________________________________

if "2. Random Forest" in modelo_a_ejecutar or "Todos" in modelo_a_ejecutar:
    print("\n\nINICIANDO MODELO 2: RANDOM FOREST (PREDICCIÓN DE PRECIOS)...")

    """# RANDOM FOREST"""

    #! pip install yfinance

    import yfinance as yf
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error # Ya presentes
    from sklearn.model_selection import train_test_split
    from IPython.display import display, Markdown # Para interpretación

    # --- NUEVA FUNCIÓN DE INTERPRETACIÓN DE REGRESIÓN ---
    def interpretar_metricas_regresion(cliente_gemini, results_df):
        if cliente_gemini is None:
            print("\n   -> Saltando interpretación de métricas (Cliente Gemini no inicializado).")
            return

        print("\n   -> 📩 Solicitando interpretación de métricas de regresión a Gemini...")

        # Formatear el DataFrame de resultados para el prompt
        datos_metricas = results_df[['Ticker', 'MAE', 'RMSE']].to_markdown(floatfmt=".2f")

        prompt = f"""
        Actúa como un analista financiero. Mis modelos de regresión (Random Forest) produjeron las siguientes métricas de error para varios tickers:

        {datos_metricas}

        Tarea:
        Explica en lenguaje sencillo qué significan el **MAE (Error Absoluto Medio)** y el **RMSE (Raíz del Error Cuadrático Medio)** para estos tickers.
        Usa uno o dos tickers como ejemplo (ej: "Para el Ticker X, un MAE de Y significa que el modelo se equivocó, en promedio, por $Y dólares en sus predicciones de precio.").
        Menciona que valores más bajos son mejores.
        """
        try:
            response = cliente_gemini.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt
            )
            display(Markdown(response.text)) # <-- CORRECTO
        except Exception as e:
            print(f"   -> ❌ Error al obtener interpretación de Gemini: {e}")
    # --- FIN DE LA NUEVA FUNCIÓN ---

    # === 1. Descargar datos de las acciones y criptomonedas ===

    # --- LÓGICA DE ACTIVOS PERSONALIZADOS ---
    if lista_de_activos_personalizada.strip():
        tickers = [t.strip().upper() for t in lista_de_activos_personalizada.split(',')]
        print(f"Usando tickers personalizados para Random Forest: {tickers}")
    else:
        tickers = ["MELI", "AMZN", "EBAY", "LIVEPOLC-1.MX", "BABA"] # Default
        print(f"Usando tickers por defecto para Random Forest: {tickers}")
    # --- FIN LÓGICA DE ACTIVOS ---

    data = {}

    for ticker in tickers:
        print(f"Descargando datos para {ticker}...")
        df_download = yf.download(ticker, start="2018-01-01", end="2025-06-20")[['Close', 'Volume']]
        if not df_download.empty:
            data[ticker] = df_download
        else:
            print(f" -> No se encontraron datos para {ticker}.")

    # === 2. Preparar los datos para el modelo ===
    results = pd.DataFrame(columns=[
        "Ticker", "MSE", "MAE", "RMSE", "ROI",
        "Ultimo Precio Real", "Ultima Prediccion"
    ])
    predictions = {}
    roi_time_series = {}

    # Actualizar la lista de tickers a solo los que tienen datos
    tickers = list(data.keys())
    if not tickers:
        print("No hay datos para ningún ticker. Saltando modelo Random Forest.")
    else:
        for ticker in tickers:
            print(f"Procesando {ticker}...")
            df = data[ticker].copy()
            df['Target'] = df['Close'].shift(-1)
            df.dropna(inplace=True)

            if df.empty or len(df) < 2:
                print(f"Datos insuficientes para {ticker} después de la preparación.")
                continue

            X = df[['Close', 'Volume']]
            y = df['Target']

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=False
            )

            if X_train.empty or y_train.empty or X_test.empty or y_test.empty:
                print(f"Datos de entrenamiento o prueba insuficientes para {ticker} después del split.")
                continue

            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            predictions[ticker] = (y_test, y_pred)

            # --- CÁLCULO DE MÉTRICAS (YA ESTABA PRESENTE) ---
            mse  = mean_squared_error(y_test, y_pred)
            mae  = mean_absolute_error(y_test, y_pred) # MAE
            rmse = np.sqrt(mse) # RMSE
            # --- FIN DE CÁLCULO ---

            roi_series = ( (y_pred - y_test.values) / y_test.values ) * 100
            roi_time_series[ticker] = pd.Series(roi_series, index=y_test.index)

            initial_price = y_test.iloc[0]
            final_price   = y_pred[-1]
            roi = (final_price - initial_price) / initial_price * 100

            ultimo_precio_real = y_test.iloc[-1]
            ultima_prediccion  = y_pred[-1]

            new_row = pd.DataFrame({
                "Ticker": [ticker],
                "MSE": [mse],
                "MAE": [mae], # MAE
                "RMSE": [rmse], # RMSE
                "ROI": [roi],
                "Ultimo Precio Real": [ultimo_precio_real],
                "Ultima Prediccion": [ultima_prediccion]
            })
            results = pd.concat([results, new_row], ignore_index=True)

        # === 3. Optimizar la ponderación de la billetera ===
        if not results.empty and "ROI" in results.columns and results["ROI"].sum() != 0:
            results["Weight"] = results["ROI"] / results["ROI"].sum()
            portfolio_roi = (results["Weight"] * results["ROI"]).sum()
        else:
            results["Weight"] = 0
            portfolio_roi = 0
            print("No se puede calcular el ROI del portafolio o las ponderaciones.")

        # === 4. Graficar predicciones vs reales ===
        plt.figure(figsize=(14, 7))
        for ticker in predictions.keys():
            y_test, y_pred = predictions[ticker]
            plt.plot(y_test.index, y_test, linestyle="--", label=f"{ticker} Real")
            plt.plot(y_test.index, y_pred,         label=f"{ticker} Predicción")
        plt.title("Predicción de Precios y Retorno de Inversión")
        plt.xlabel("Fecha")
        plt.ylabel("Precio de Cierre")
        plt.legend()
        plt.grid()
        plt.show()

        # === 5. Graficar métricas ===
        if not results.empty:
            plt.figure(figsize=(12, 6))
            x = np.arange(len(tickers))
            width = 0.2
            plt.bar(x - width, results["MSE"],  width, label="MSE")
            plt.bar(x,         results["MAE"],  width, label="MAE") # MAE
            plt.bar(x + width,results["RMSE"], width, label="RMSE") # RMSE
            plt.bar(x + 2*width, results["ROI"], width, label="ROI (%)")
            plt.xticks(x, results["Ticker"])
            plt.title("Métricas de Validación y ROI")
            plt.xlabel("Activo")
            plt.ylabel("Valor")
            plt.legend()
            plt.grid()
            plt.show()
        else:
            print("No hay resultados para graficar métricas.")


        # === 6. Graficar serie de tiempo del ROI ===
        plt.figure(figsize=(14, 7))
        for ticker, serie in roi_time_series.items():
            plt.plot(serie.index, serie, label=f"{ticker} ROI (%)")
        plt.title("Serie de Tiempo del ROI por Activo")
        plt.xlabel("Fecha")
        plt.ylabel("ROI (%)")
        plt.legend()
        plt.grid()
        plt.show()

        # === 7. Gráfico de pastel de ponderaciones ===
        if not results.empty and "Weight" in results.columns and (results["Weight"] >= 0).all():
            plt.figure(figsize=(8, 8))
            plt.pie(results["Weight"], labels=results["Ticker"], autopct='%1.1f%%',
                    startangle=140, colors=plt.cm.tab10.colors)
            plt.title("Ponderaciones de la Cartera")
            plt.show()
        else:
            print("\nSkipping pie chart: Cannot plot pie chart with negative weights (due to negative ROI) or no results.")


        # === 8. Mostrar resultados finales ===
        print("\nResultados de la Billetera Optimizada:")
        print(results[[
            "Ticker","MSE","MAE","RMSE","ROI",
            "Ultimo Precio Real","Ultima Prediccion","Weight"
        ]])
        print(f"\nRetorno Total de la Cartera: {portfolio_roi:.2f}%")

        # === 9. Guardar resultados en un archivo Excel ===
        if not results.empty:
            results.to_excel('prediccion_de_este_script.xlsx', index=False)
            print("\n✅ Archivo guardado como prediccion_de_este_script.xlsx en tu directorio de Colab.")
        else:
            print("\nNo se guardó el archivo Excel (no hay resultados).")

        # --- 10. INTERPRETACIÓN DE MÉTRICAS DE REGRESIÓN (NUEVO) ---
        if not results.empty:
            print("\n--- Interpretación de Métricas de Error (MAE/RMSE) ---")
            interpretar_metricas_regresion(gemini_client_global, results)
        # --- FIN DE LA NUEVA SECCIÓN ---

    print("\n...FIN DEL MODELO 2: RANDOM FOREST.")

#_______________________________________________________________________________________________________________________________________________________________________________________________________________________
# BLOQUE 3: RED NEURONAL (LSTM)
# (Este bloque ha sido MODIFICADO)
#_______________________________________________________________________________________________________________________________________________________________________________________________________________________

if "3. Red Neuronal (LSTM)" in modelo_a_ejecutar or "Todos" in modelo_a_ejecutar:
    print("\n\nINICIANDO MODELO 3: RED NEURONAL (LSTM)...")

    """# RED NEURONAL | LONG SHORT TERM MEMORY "LSTM"""

    #! pip install tensorflow
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)

    import yfinance as yf
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import MinMaxScaler
    # MÉTRICAS DE REGRESIÓN (YA PRESENTES)
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    from IPython.display import display, Markdown

    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense
    except ImportError:
        print("Instalando TensorFlow... (puede requerir reiniciar el runtime)")
        !pip install tensorflow
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense

    # --- FUNCIÓN DE INTERPRETACIÓN (ACTUALIZADA) ---
    def interpretar_grafica_lstm(cliente_gemini, ticker_name, results_df, mae, rmse):
        """
        Utiliza Gemini para interpretar los resultados de la predicción LSTM, incluyendo MAE y RMSE.
        """
        if cliente_gemini is None:
            print("   -> Saltando interpretación (Cliente Gemini no inicializado).")
            return

        if results_df.empty:
            print("   -> Saltando interpretación (No hay resultados para analizar).")
            return

        print(f"   -> 📩 Solicitando interpretación a Gemini para {ticker_name}...")

        datos_prediccion = results_df.to_markdown(floatfmt=".2f")

        # Crear sección de métricas solo si MAE y RMSE no son None
        metricas_texto = ""
        if mae is not None and rmse is not None:
            metricas_texto = f"""
        Métricas de Error Calculadas:
        - MAE (Error Absoluto Medio): {mae:.2f}
        - RMSE (Raíz del Error Cuadrático Medio): {rmse:.2f}
        """
        else:
             metricas_texto = "Métricas de Error: No se pudieron calcular (no hay datos 'Actual' para comparar)."

        prompt = f"""
        Actúa como un analista financiero. Tu objetivo es interpretar un gráfico de predicción de precios para un usuario novato.

        Datos de Predicción para {ticker_name}:
        {datos_prediccion}

        {metricas_texto}

        El DataFrame muestra el precio 'Actual' y la 'Predicción' del modelo.

        Tarea:
        Basado *únicamente* en esta tabla de datos y las métricas, proporciona una interpretación breve (3-4 frases):
        1.  ¿La 'Predicción' es alcista (sube), bajista (baja) o lateral (se mantiene)?
        2.  Compara la 'Predicción' con el precio 'Actual' (si está presente). ¿El modelo parece acertar la tendencia?
        3.  Explica qué significa el valor de **MAE** (ej: "El modelo se equivocó en promedio por $X...").
        4.  Menciona si el **RMSE** es mucho más grande que el MAE, lo que implicaría que hubo algunos errores muy grandes.

        Formatea la salida como Markdown claro y conciso.
        """

        try:
            response = cliente_gemini.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt
            )
            display(Markdown(response.text)) # <-- CORRECTO
        except Exception as e:
            print(f"   -> ❌ Error al obtener interpretación de Gemini: {e}")
    # --- FIN DE LA FUNCIÓN ACTUALIZADA ---


    # --- Parámetros ---

    # --- LÓGICA DE ACTIVOS MODIFICADA (PARA BUCLE) ---
    if lista_de_activos_personalizada.strip():
        tickers_lstm = [t.strip().upper() for t in lista_de_activos_personalizada.split(',')]
        print(f"Usando tickers personalizados para LSTM: {tickers_lstm}")
    else:
        tickers_lstm = ["KOF"] # Default (ahora como lista)
        print(f"Usando ticker por defecto para LSTM: {tickers_lstm}")
    # --- FIN LÓGICA DE ACTIVOS ---

    start_date  = "2020-06-01"
    train_end   = "2025-06-30"
    n_lags      = 10
    horizon     = 7

    # --- BUCLE PRINCIPAL PARA CADA TICKER ---
    for ticker in tickers_lstm:

        print("\n" + "=" * 80)
        print(f"📈 PROCESANDO TICKER (LSTM): {ticker}")
        print("=" * 80)

        # --- 1) Descarga de Datos ---
        print(f"Descargando datos para {ticker}...")
        end_download = (pd.to_datetime(train_end)
                             + pd.Timedelta(days=horizon*2)).strftime("%Y-%m-%d")
        df = yf.download(
            ticker,
            start=start_date,
            end=end_download,
            auto_adjust=True,
            progress=False
        )[["Close"]].dropna()

        if df.empty:
            print(f"No se encontraron datos para {ticker}. Saltando este ticker.")
            continue

        # --- 2) Escalado de Datos ---
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(df[['Close']])

        # --- 3) Creación de Secuencias para LSTM ---
        X, y = [], []
        for i in range(n_lags, len(scaled_data)):
            X.append(scaled_data[i-n_lags:i, 0])
            y.append(scaled_data[i, 0])

        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))

        # --- 4) Definición del Punto de Corte (Split) ---
        split_index = np.argmax(df.index >= pd.to_datetime(train_end))
        if split_index == 0 and df.index[-1] < pd.to_datetime(train_end):
            print("Todos los datos son anteriores a la fecha de corte. Usando todos los datos para entrenar (sin predicción futura).")
            split_index = len(X)

        X_train, y_train = X[:split_index], y[:split_index]

        if X_train.shape[0] < n_lags:
            print(f"No hay suficientes datos de entrenamiento para {ticker} (muestras: {X_train.shape[0]}, se necesitan al menos {n_lags}). Saltando este ticker.")
            continue

        # --- 5) Construcción y Entrenamiento del Modelo LSTM ---
        print(f"--- Entrenando modelo LSTM para {ticker}... ---")
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(n_lags, 1)))
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dense(units=25))
        model.add(Dense(units=1))

        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X_train, y_train, batch_size=32, epochs=50, verbose=0)
        print("--- Entrenamiento finalizado. ---")

        # --- 6) Predicción Iterativa ---
        print(f"\n--- Prediciendo de forma iterativa para {ticker}... ---")
        future_predictions_scaled = []

        last_sequence = X_train[-1]
        current_batch = last_sequence.reshape(1, n_lags, 1)

        for i in range(horizon):
            next_pred_scaled = model.predict(current_batch, verbose=0)
            future_predictions_scaled.append(next_pred_scaled[0, 0])
            new_step = next_pred_scaled.reshape(1, 1, 1)
            current_batch = np.append(current_batch[:, 1:, :], new_step, axis=1)

        print("--- Predicción finalizada. ---")

        # --- 7) Preparación de Resultados ---
        y_pred = scaler.inverse_transform(np.array(future_predictions_scaled).reshape(-1, 1))
        actual_values = df['Close'].iloc[split_index : split_index + horizon]

        try:
            start_date_pred = df.index[split_index]
        except IndexError:
            start_date_pred = df.index[-1] + pd.Timedelta(days=1)


        results = pd.DataFrame({
            'Predicción': y_pred.flatten()
        }, index=pd.date_range(start=start_date_pred, periods=horizon, freq='B'))

        if not actual_values.empty:
            results['Actual'] = actual_values.values[:horizon]

        print(f"\n=== Predicción vs Precio Actual para {ticker} ===")
        print(results)

        # --- 7.1. MÉTRICAS DE REGRESIÓN (NUEVO) ---
        print("\n--- Métricas de Error de Predicción ---")
        mae_lstm = None
        rmse_lstm = None
        if 'Actual' in results.columns and not results['Actual'].isnull().all():
            # Asegurarse de que no haya NaNs en la comparación
            valid_results = results.dropna(subset=['Actual', 'Predicción'])
            if not valid_results.empty:
                mae_lstm = mean_absolute_error(valid_results['Actual'], valid_results['Predicción'])
                mse_lstm = mean_squared_error(valid_results['Actual'], valid_results['Predicción'])
                rmse_lstm = np.sqrt(mse_lstm)

                print(f"   -> MAE (Error Absoluto Medio): {mae_lstm:.2f}")
                print(f"   -> RMSE (Raíz Error Cuadrático Medio): {rmse_lstm:.2f}")
            else:
                print("   -> No hay suficientes datos superpuestos para calcular métricas.")
        else:
            print("   -> No se pueden calcular métricas (no hay datos 'Actual' para comparar).")
        # --- FIN DE LA NUEVA SECCIÓN ---


        # --- 8) Visualización ---
        plt.figure(figsize=(14, 7))
        plt.plot(df.index, df['Close'], color='gray', alpha=0.6, label='Histórico Close')
        plt.plot(results.index, results['Predicción'], 'x--', color='red', label='Predicción Futura')
        if 'Actual' in results.columns:
            plt.plot(results.index, results['Actual'], 'o-', color='blue', label='Actual (Test)')

        if split_index > 0 and split_index < len(df.index):
            plt.axvline(df.index[split_index-1], color='k', linestyle='--', label='Fin de Entrenamiento')

        plt.title(f"Predicción de {ticker} con LSTM ({n_lags}-días → {horizon}-días)")
        plt.xlabel("Fecha")
        plt.ylabel("Precio de Cierre (USD)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        # --- 9) INTERPRETACIÓN (ACTUALIZADO) ---
        print("\n--- Interpretación de la Gráfica y Métricas ---")
        # Pasamos los nuevos valores de métricas a la función
        interpretar_grafica_lstm(gemini_client_global, ticker, results, mae_lstm, rmse_lstm)
        # --- FIN DE INTERPRETACIÓN ---

    print("\n...FIN DEL MODELO 3: RED NEURONAL (LSTM).")

#_______________________________________________________________________________________________________________________________________________________________________________________________________________________
# BLOQUE 4: BOT (GATE.IO CON RANDOM FOREST)
# (Este bloque ha sido MODIFICADO con una ADVERTENCIA)
#_______________________________________________________________________________________________________________________________________________________________________________________________________________________

if "4. Bot (Gate.io" in modelo_a_ejecutar or "Todos" in modelo_a_ejecutar:
    print("\n\nINICIANDO MODELO 4: BOT (GATE.IO CON RANDOM FOREST)...")

    # --- (NUEVA ADVERTENCIA) ---
    print("="*80)
    print("⚠️ ADVERTENCIA: Este modelo se conecta a Gate.io y SOLO acepta tickers de cripto-futuros (ej: BTC_USDT, ETH_USDT).")
    print("   Si ingresó tickers de acciones (como NVDA, MSFT), este bloque fallará con 'CONTRACT_NOT_FOUND'.")
    print("="*80)
    # --- FIN DE ADVERTENCIA ---

    """# BOT DE PREDICCIÓN"""
    """# REBALANCEO DE CARTERAS DE INVERSIÓN CON GATE.IO Y RANDOM FOREST"""

    # ⚠ PASO 0: INSTALACIÓN EN COLAB (¡Ejecuta esto primero en una celda separada!)
    #! pip install gate-api pandas scikit-learn numpy openpyxl matplotlib google-genai

    # Importaciones del Bot
    import time
    import sys
    import logging
    import json
    from datetime import datetime
    # from google.colab import userdata # Ya importado globalmente
    from sklearn.ensemble import RandomForestRegressor
    import matplotlib.pyplot as plt
    # from google import genai # Ya importado globalmente
    from google.genai.errors import APIError

    # Importaciones de Gate.io (con manejo de error)
    try:
        import gate_api
        from gate_api.exceptions import ApiException, GateApiException
    except ImportError:
        print("Instalando gate-api...")
        !pip install gate-api
        import gate_api
        from gate_api.exceptions import ApiException, GateApiException

    # Importaciones estándar (algunas pueden ser redundantes, pero asegura que el bloque funcione)
    import pandas as pd
    import numpy as np


    # --- Configuración de logging ---
    # Reiniciar logging para este bloque
    logging.shutdown()
    import importlib
    importlib.reload(logging)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    # ——————————————————————————————————————————————————————————————————————
    # 1) PARÁMETROS DE USUARIO Y SEGURIDAD
    # ——————————————————————————————————————————————————————————————————————

    # Definir variable global para salir del bloque si fallan las claves
    BOT_CONTINUAR_EJECUCION = True

    # 🔑 LECTURA SEGURA DE CREDENCIALES DESDE SECRETOS DE COLAB 🔑 (MODIFICADO)
    try:
        API_KEY = userdata.get('GATE_API_KEY')
        API_SECRET = userdata.get('GATE_API_SECRET')
        # GEMINI_API_KEY ya fue cargada y verificada globalmente

        if not API_KEY or not API_SECRET:
            raise ValueError("Las claves de Gate.io (GATE_API_KEY o GATE_API_SECRET) no se encontraron.")
        if gemini_client_global is None:
             raise ValueError("El cliente de Gemini no se inicializó globalmente (revisar Celda 1).")

        # Esta es una validación para el resto del script del bot
        GEMINI_API_KEY = "key_cargada_globalmente"
        logging.info("Cliente de Gemini y claves de Gate.io asignados.")

    except Exception as e:
        logging.critical(f"[ERROR CRÍTICO DE CONFIGURACIÓN] {e}")
        logging.critical("SALIENDO DEL BLOQUE DEL BOT.")
        BOT_CONTINUAR_EJECUCION = False

    # --- Cartera de Inversión y Parámetros ---

    # --- LÓGICA DE ACTIVOS PERSONALIZADOS ---
    if lista_de_activos_personalizada.strip():
        # Para el Bot, los tickers deben tener formato específico (ej: BTC_USDT)
        SYMBOLS = [t.strip().upper() for t in lista_de_activos_personalizada.split(',')]
        print(f"Usando símbolos personalizados para el Bot: {SYMBOLS}")
    else:
        SYMBOLS = ["BTC_USDT", "XRP_USDT", "SOL_USDT", "DOGE_USDT", "SHIB_USDT", "PEPE_USDT", "ETH_USDT"] # Default
        print(f"Usando símbolos por defecto para el Bot: {SYMBOLS}")
    # --- FIN LÓGICA DE ACTIVOS ---

    SETTLE = "usdt"
    TIMEFRAME = "1m"
    LEVERAGE = "3"
    MAX_TOTAL_INVESTMENT_USD = 100.0 # Capital total a distribuir (LONG + SHORT)

    # --- Parámetros de Riesgo (Fallback si no hay predicciones) ---
    SL_PERCENT = 0.015  # 1.5% de pérdida
    TP_PERCENT = 0.025  # 2.5% de ganancia

    # --- Parámetros de Cierre (RSI) ---
    RSI_EXIT_LONG = 70  # Cerrar LONG si RSI >= 70
    RSI_EXIT_SHORT = 30 # Cerrar SHORT si RSI <= 30

    # --- Configuración de Gemini --- (MODIFICADO)
    MODEL = 'gemini-2.5-flash'
    if BOT_CONTINUAR_EJECUCION:
        gemini_client = gemini_client_global # Usar el cliente global
        if gemini_client is None:
            logging.error("Asignación de cliente Gemini falló.")
            BOT_CONTINUAR_EJECUCION = False
    else:
        gemini_client = None


    # --- Parámetros de Archivo ---
    EXCEL_FILENAME = "portfolio_data.xlsx"

    # --- Parámetros de Random Forest ---
    RF_ESTIMATORS = 100
    RF_RANDOM_STATE = 42
    TRAIN_DATA_LIMIT = 1000  # Máximo de barras para entrenamiento (aprox. 16 horas en 1m)
    PREDICT_HORIZON = 60  # Predicción a 60 minutos adelante
    MIN_TRAIN_SAMPLES = 160  # Mínimo de muestras para entrenar

    # ——————————————————————————————————————————————————————————————————————
    # 2) FUNCIONES AUXILIARES Y IA
    # ——————————————————————————————————————————————————————————————————————

    def log_notification(message):
        """Registra notificaciones en el log."""
        logging.info(f"[NOTIFICACION] {message}")

    def init_exchange():
        """Inicializa la conexión y establece el apalancamiento."""
        if not BOT_CONTINUAR_EJECUCION: return None

        is_testnet = True
        if is_testnet:
            host_url = "https://api-testnet.gateapi.io/api/v4"
            logging.info("[INIT] Conectando al Testnet de Gate.io FUTURES...")
        else:
            host_url = "https://api.gateio.ws/api/v4"
            logging.info("[INIT] Conectando al entorno real de Gate.io FUTURES...")

        configuration = gate_api.Configuration(key=API_KEY, secret=API_SECRET, host=host_url)
        api_client = gate_api.ApiClient(configuration)
        futures_api = gate_api.FuturesApi(api_client)

        try:
            futures_api.list_futures_accounts(settle=SETTLE)
            logging.info("[OK] Credenciales válidas y conexión exitosa.")
            for symbol in SYMBOLS:
                try:
                    futures_api.update_position_leverage(settle=SETTLE, contract=symbol, leverage=LEVERAGE)
                except Exception as e:
                    logging.warning(f"No se pudo establecer apalancamiento {LEVERAGE}x para {symbol}: {e}")
            return futures_api
        except GateApiException as ex:
            logging.critical(f"[ERROR FATAL] Fallo al conectar con la API: {ex.label}")
            return None
        except Exception as e:
            logging.critical(f"[ERROR FATAL] Fallo desconocido al conectar: {e}")
            return None

    def get_contract_details(client, symbol):
        """Obtiene el multiplicador del contrato."""
        if client is None: return None
        try:
            contract = client.get_futures_contract(settle=SETTLE, contract=symbol)
            multiplier = float(contract.quanto_multiplier)
            return {"quanto_multiplier": multiplier}
        except GateApiException as e:
            logging.warning(f"No se pudo obtener detalles del contrato para {symbol}: {e.label}")
            return None
        except Exception as e:
            logging.warning(f"Error desconocido en get_contract_details para {symbol}: {e}")
            return None


    def place_market_order(client, symbol, size):
        """Coloca una orden de mercado y devuelve el precio de llenado."""
        if client is None: return None
        side = "COMPRA" if size > 0 else "VENTA"
        logging.info(f"Intentando colocar orden: {side} {abs(size)} contratos de {symbol}...")
        try:
            order = gate_api.FuturesOrder(contract=symbol, size=int(size), price='0', tif='ioc')
            created_order = client.create_futures_order(SETTLE, futures_order=order)
            time.sleep(1)
            filled_order = client.get_futures_order(SETTLE, created_order.id)

            if filled_order.status == 'finished' and filled_order.fill_price:
                fill_price = float(filled_order.fill_price)
                logging.info(f"✅ Orden ejecutada para {symbol}. Precio promedio: ${fill_price:,.4f}")
                return fill_price
            else:
                logging.error(f"La orden no se ejecutó correctamente para {symbol}.")
                return None
        except GateApiException as ex:
            logging.error(f"Error de API al colocar orden {symbol}: {ex.label}")
            return None

    def fetch_data_and_indicators(client, symbol, limit=100):
        """Obtiene datos y calcula los indicadores (MA, RSI, Volumen)."""
        if client is None: return pd.DataFrame()
        try:
            bars = client.list_futures_candlesticks(settle=SETTLE, contract=symbol, interval=TIMEFRAME, limit=limit)
            df = pd.DataFrame([{"timestamp": int(bar.t), "open": float(bar.o), "high": float(bar.h), "low": float(bar.l), "close": float(bar.c), "volume": float(bar.v)} for bar in bars])
            df["dt"] = pd.to_datetime(df["timestamp"], unit='s')

            # Cálculo de Indicadores
            df['MA_20'] = df['close'].rolling(window=20).mean()
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            RS = gain / loss
            df['RSI'] = 100 - (100 / (1 + RS))

            return df.dropna()
        except Exception as e:
            logging.error(f"Error al obtener datos/indicadores para {symbol}: {e}", exc_info=True)
            return pd.DataFrame()

    def prepare_features(df):
        """Prepara características para el modelo Random Forest."""
        df = df.copy()
        df['lag1'] = df['close'].shift(1)
        df['lag2'] = df['close'].shift(2)
        df['lag3'] = df['close'].shift(3)
        # Ya incluye MA_20, RSI, volume
        return df

    def plot_rf_predictions(symbol, model, df_train):
        """Grafica la serie de tiempo de predicciones vs actual para validación."""
        if model is None or df_train.empty:
            logging.warning(f"No se puede graficar para {symbol}: modelo o datos inválidos.")
            return

        df = prepare_features(df_train)
        df = df.dropna()

        if len(df) < PREDICT_HORIZON + 1:
            logging.warning(f"Datos insuficientes para graficar {symbol}.")
            return

        features = ['lag1', 'lag2', 'lag3', 'MA_20', 'RSI', 'volume']
        X = df[features].iloc[:-PREDICT_HORIZON]

        if len(X) == 0:
            logging.warning(f"No hay features para predecir en {symbol}.")
            return

        predictions = model.predict(X)
        times = df['dt'].iloc[PREDICT_HORIZON:]
        actual = df['close'].iloc[PREDICT_HORIZON:]

        plt.figure(figsize=(12, 6))
        plt.plot(times, actual, label='Actual Close')
        plt.plot(times, predictions, label='Predicted Close (60 min ahead)')
        plt.title(f'Random Forest Predictions vs Actual for {symbol}')
        plt.xlabel('Time')
        plt.ylabel('Price')
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    def train_models(client, models):
        """Entrena o actualiza los modelos Random Forest para cada símbolo y grafica las predicciones."""
        if client is None: return models
        for symbol in SYMBOLS:
            try:
                df_train = fetch_data_and_indicators(client, symbol, limit=TRAIN_DATA_LIMIT)
                if df_train.empty:
                    logging.warning(f"No se pudieron obtener datos históricos para {symbol}. Saltando entrenamiento.")
                    continue

                df_train = prepare_features(df_train)
                df_train = df_train.dropna()

                if len(df_train) < MIN_TRAIN_SAMPLES:
                    logging.warning(f"Datos insuficientes para entrenar {symbol} ({len(df_train)} muestras). Saltando.")
                    continue

                features = ['lag1', 'lag2', 'lag3', 'MA_20', 'RSI', 'volume']
                X = df_train[features].iloc[:-PREDICT_HORIZON]
                y = df_train['close'].iloc[PREDICT_HORIZON:]

                if len(X) < 10:  # Mínimo razonable
                    logging.warning(f"Muestras de entrenamiento insuficientes para {symbol} después del shift.")
                    continue

                model = RandomForestRegressor(n_estimators=RF_ESTIMATORS, random_state=RF_RANDOM_STATE)
                model.fit(X, y)
                models[symbol] = model
                logging.info(f"✅ Modelo Random Forest actualizado para {symbol} con {len(X)} muestras.")

                # Graficar las predicciones
                plot_rf_predictions(symbol, model, df_train)

            except Exception as e:
                logging.error(f"Error al entrenar modelo para {symbol}: {e}")

        return models

    def get_predictions(model, current_features):
        """Obtiene predicciones de precio (low, high, expected, variance) usando todos los árboles."""
        if model is None:
            return None, None, None, None

        tree_preds = [est.predict(current_features)[0] for est in model.estimators_]
        predicted_low = min(tree_preds)
        predicted_high = max(tree_preds)
        expected = np.mean(tree_preds)
        variance = np.var(tree_preds)

        return predicted_low, predicted_high, expected, variance

    def get_gemini_signal(df, symbol):
        """
        Obtiene la señal y la opinión de Gemini.
        Respuesta esperada: 'SIGNAL: [LONG|SHORT|HOLD] | OPINION: [tu justificación]'
        """
        if gemini_client is None:
            return 'HOLD', 'Cliente de Gemini no inicializado.'

        if df.empty:
            return 'HOLD', 'Datos insuficientes.'

        last = df.iloc[-1]

        # Preparamos el input estructurado para Gemini
        tech_data = {
            "symbol": symbol,
            "timeframe": TIMEFRAME,
            "close_price": f"{last['close']:.4f}",
            "MA_20": f"{last['MA_20']:.4f}",
            "RSI": f"{last['RSI']:.2f}",
            "volume": f"{last['volume']:.2f}"
        }

        prompt = f"""
        Actúa como un gestor de trading de cartera. Tu objetivo es proporcionar una señal de entrada.
        Analiza los siguientes datos técnicos, que se proporcionan en formato JSON:

        {json.dumps(tech_data, indent=2)}

        Basado en el análisis, donde el precio, el RSI y el volumen son clave:
        1. Si el precio está por encima de la MA_20, la señal es 'LONG'.
        2. Si el precio está por debajo de la MA_20, la señal es 'SHORT'.
        3. Usa 'HOLD' SÓLO si el RSI es extremo (>70 o <30), o si el precio está muy cerca (menos del 0.05%) de la MA_20.
        4. El objetivo es invertir en cada activo con una señal clara.

        Tu respuesta DEBE estar estrictamente en el siguiente formato, donde la OPINION debe ser una justificación concisa:
        SIGNAL: [LONG|SHORT|HOLD] | OPINION: [tu justificación]
        """

        try:
            response = gemini_client.models.generate_content(
                model=MODEL,
                contents=prompt
            )

            # Parseo de la respuesta
            full_text = response.text.strip().upper()

            if '| OPINION:' in full_text:
                parts = full_text.split('| OPINION:')
                signal_part = parts[0].replace('SIGNAL:', '').strip()
                opinion_part = parts[1].strip()

                signal = signal_part.split()[-1] if signal_part else 'HOLD'

                if signal in ['LONG', 'SHORT', 'HOLD']:
                    return signal, opinion_part

            logging.warning(f"Respuesta de Gemini mal formateada. Usando HOLD. Respuesta completa: {full_text}")
            return 'HOLD', 'Respuesta de IA mal formateada o ambigua.'

        except APIError as e:
            logging.error(f"Error en la API de Gemini: {e}")
            return 'HOLD', f"Error de API: {e}"
        except Exception as e:
            logging.error(f"Error general al obtener señal de Gemini: {e}")
            return 'HOLD', 'Error interno al procesar IA.'

    def save_to_excel(dataframes_dict, filename):
        """Guarda múltiples DataFrames en un solo archivo Excel (diferentes hojas)."""
        try:
            import openpyxl
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                for symbol, df in dataframes_dict.items():
                    df_export = df.copy()
                    if 'Gemini_Signal' not in df_export.columns:
                            df_export['Gemini_Signal'] = 'N/A'
                    df_export.to_excel(writer, sheet_name=symbol.split('_')[0], index=False)
            logging.info(f"💾 Datos de Cartera guardados localmente en Colab: {filename}")
            return True
        except Exception as e:
            logging.error(f"Error al guardar el archivo Excel: {e}")
            return False

    def plot_and_display_allocation(allocation_data, total_invested):
        """Genera y muestra un gráfico de pastel de la asignación de capital."""
        labels = list(allocation_data.keys())
        sizes = list(allocation_data.values())

        data = [(labels[i], sizes[i]) for i in range(len(sizes)) if sizes[i] > 0]
        if not data:
            logging.warning("No hay posiciones activas para graficar.")
            return

        labels, sizes = zip(*data)

        fig, ax = plt.subplots(figsize=(8, 8))

        def make_autopct(values):
            def my_autopct(pct):
                val = int(round(pct * total_invested / 100.0))
                return f'{pct:.1f}%\n(${val})'
            return my_autopct

        ax.pie(sizes, labels=labels, autopct=make_autopct(sizes), startangle=90, shadow=True, wedgeprops={'edgecolor': 'black'})
        ax.axis('equal')
        ax.set_title(f'Distribución de Capital Activo (Total: ${total_invested:.2f} apalancados)')
        plt.show()

    # ——————————————————————————————————————————————————————————————————————
    # 3) LÓGICA PRINCIPAL DEL BOT DE CARTERA
    # ——————————————————————————————————————————————————————————————————————

    def main_bot():
        if not BOT_CONTINUAR_EJECUCION:
            logging.error("No se ejecutará main_bot() debido a un error de configuración de claves.")
            return

        client = init_exchange()
        if client is None:
            logging.error("No se pudo inicializar el cliente del exchange. Abortando bot.")
            return

        portfolio_status = {}
        for symbol in SYMBOLS:
            details = get_contract_details(client, symbol)
            if details:
                logging.info(f"Procesando {symbol} con multiplicador {details.get('quanto_multiplier')}")
                # El código original se cortaba aquí, así que simulamos una ejecución simple.
            else:
                logging.warning(f"No se pudieron obtener detalles para {symbol}. Se omitirá.")

        # ... (Resto de la lógica de 'main' que faltaba en el prompt) ...
        # ...

        logging.info("Simulación de ejecución de 'main()' del bot completada (el código original estaba incompleto).")
        logging.info("Entrenando modelos para el bot...")
        models_bot = {}
        models_bot = train_models(client, models_bot)
        logging.info(f"Modelos del bot entrenados para: {list(models_bot.keys())}")


    # Ejecutar la lógica principal del bot
    main_bot()

    print("\n...FIN DEL MODELO 4: BOT.")

print("\n" + "=" * 80)
print(f"TODOS LOS PROCESOS SELECCIONADOS ({modelo_a_ejecutar}) HAN FINALIZADO.")

#@title 📊 Celda 2.1: Analista Técnico de Tickers (Tiempo Real)
#@markdown Ingrese los tickers separados por comas (ej: `AAPL, NVDA, BTC-USD`) y ejecute.

tickers_input = "NVDA, AAPL" #@param {type:"string"}

import time
from google.genai.types import Tool, GenerateContentConfig, GoogleSearch
from IPython.display import display, Markdown

# --- VERIFICACIÓN DE CLIENTE ---
if 'gemini_client_global' not in globals() or gemini_client_global is None:
    print("⚠️ El cliente Gemini no está definido. Por favor, ejecute primero la Celda 1.")
else:
    # Procesar la lista de tickers
    lista_tickers = [t.strip().upper() for t in tickers_input.split(',') if t.strip()]

    print(f"🔍 Iniciando análisis para: {lista_tickers}")
    print("=" * 80)

    def analizar_ticker(cliente, ticker):
        """
        Analiza un solo ticker usando Search Grounding para buscar indicadores técnicos recientes.
        """
        print(f"⏳ Analizando {ticker} (buscando datos en vivo)...")

        prompt = f"""
        Actúa como un experto en análisis técnico (Chartist). Necesito un análisis técnico URGENTE y EN TIEMPO REAL para el activo: {ticker}.

        Usa Google Search para encontrar los datos DE HOY (últimas horas) sobre precio y análisis técnico.
        NO inventes números. Si no encuentras un dato exacto, da una estimación basada en las noticias recientes encontradas.

        Genera un reporte breve con esta estructura exacta:

        ### 📈 Análisis de {ticker}
        * **Precio Actual:** (Encontrar precio más reciente)
        * **Sentimiento:** (Alcista / Bajista / Neutral)
        * **Indicadores Clave (Búsqueda):**
            * RSI (aprox):
            * Soporte Inmediato:
            * Resistencia Inmediata:
        * **Resumen Técnico:** Breve explicación de 2 frases sobre la estructura del gráfico (ej: cruce de medias, rebote en soporte, ruptura de máximos).
        * **Veredicto:** **(COMPRAR / VENDER / ESPERAR)** (Justifica en 1 frase corta).

        Formato: Markdown limpio.
        """

        try:
            configuracion_herramientas = GenerateContentConfig(
                tools=[Tool(google_search=GoogleSearch())],
                response_modalities=["TEXT"]
            )

            response = cliente.models.generate_content(
                model='gemini-2.0-flash',
                contents=prompt,
                config=configuracion_herramientas
            )
            return response.text
        except Exception as e:
            return f"❌ Error analizando {ticker}: {e}"

    # --- BUCLE DE ANÁLISIS ---
    for ticker in lista_tickers:
        analisis = analizar_ticker(gemini_client_global, ticker)
        display(Markdown(analisis))
        print("---")
        # Pequeña pausa para no saturar el rate limit si tienes muchos tickers
        time.sleep(1)

    print("\n✅ Análisis completado.")
    print("⚠️ Descargo de responsabilidad: Esto es un análisis generado por IA. No es asesoramiento financiero profesional.")

#@title 💬 Celda 3: Chat con el Analista (Corregido)
#@markdown Ejecute esta celda para iniciar una conversación. Escriba `salir` para terminar.

from google.genai.types import Tool, GenerateContentConfig, GoogleSearch
from IPython.display import display, Markdown

# --- VERIFICACIÓN ---
if 'gemini_client_global' not in globals() or gemini_client_global is None:
    print("⚠️ El cliente Gemini no está definido. Ejecute la Celda 1.")
else:
    print("🤖 Iniciando sesión de chat financiera...")

    # 1. Configuración del Chat
    configuracion_chat = GenerateContentConfig(
        tools=[Tool(google_search=GoogleSearch())],
        response_modalities=["TEXT"],
        temperature=0.7,
        # Opcional: Puedes pasar la instrucción del sistema aquí directamente
        system_instruction="Eres un asesor financiero experto. Usa la búsqueda de Google para datos actuales. Sé conciso."
    )

    # 2. Crear la sesión de chat (Sin historial manual para evitar errores de validación)
    # El system_instruction arriba ya define la personalidad, así que podemos iniciar el chat limpio.
    chat_session = gemini_client_global.chats.create(
        model='gemini-2.0-flash',
        config=configuracion_chat
    )

    print("✅ Chat activo. Pregunte sobre cualquier activo o noticia.")
    print("----------------------------------------------------------")

    # 3. Bucle de interacción
    while True:
        try:
            user_input = input("\n👤 Tú: ")

            if user_input.lower() in ['salir', 'exit', 'quit', 'fin']:
                print("🛑 Sesión finalizada.")
                break

            if not user_input.strip():
                continue

            print("🤖 Gemini (Pensando/Buscando...):")

            # Enviar mensaje
            response = chat_session.send_message(user_input)

            # Mostrar respuesta
            if response.text:
                display(Markdown(response.text))
            else:
                print("⚠️ (Sin respuesta de texto, puede haber sido bloqueada por seguridad)")
            print("-" * 40)

        except Exception as e:
            print(f"❌ Error en el chat: {e}")
            break

#@title 📧 Celda 4: Generar Reporte y Enviar por Email
#@markdown Genera el reporte financiero y lo envía automáticamente a tu correo.

import smtplib
import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from google.colab import userdata
from google.genai.types import Tool, GenerateContentConfig, GoogleSearch
from IPython.display import display, Markdown

# --- CONFIGURACIÓN ---
# Intenta recuperar tickers previos
if 'tickers_input' in globals():
    tickers_email = tickers_input
else:
    tickers_email = "BTC-USD, SPY, NVDA" # Default

fecha_hoy = datetime.datetime.now().strftime("%Y-%m-%d")

# --- PASO 1: GENERAR EL REPORTE CON GEMINI ---
if 'gemini_client_global' not in globals() or gemini_client_global is None:
    print("❌ Error: Ejecuta primero la Celda 1 para iniciar Gemini.")
else:
    print(f"🧠 Generando análisis para: {tickers_email}...")

    prompt_email = f"""
    Escribe un 'Briefing Diario de Inversión' ejecutivo para enviar por email.
    Activos: {tickers_email}.
    Usa Google Search para datos de HOY.

    Formato HTML simple (usa etiquetas <b>, <br>, <h2>):
    1. <h2>Resumen Global</h2>: 2 líneas sobre el sentimiento general.
    2. <h2>Análisis Rápido</h2>: Lista de viñetas para cada activo con precio actual y señal (Compra/Venta).
    3. <h2>Conclusión</h2>: 1 frase final.

    NO uses Markdown, usa HTML directamente para que se vea bien en el correo.
    """

    try:
        # Configurar búsqueda
        config_tools = GenerateContentConfig(
            tools=[Tool(google_search=GoogleSearch())],
            response_modalities=["TEXT"]
        )

        response = gemini_client_global.models.generate_content(
            model='gemini-2.0-flash',
            contents=prompt_email,
            config=config_tools
        )
        cuerpo_html = response.text
        print("✅ Reporte generado.")

        # --- PASO 2: PREPARAR EL ENVÍO ---
        try:
            gmail_user = userdata.get('GMAIL_USER')
            gmail_pass = userdata.get('GMAIL_APP_PASSWORD')

            if not gmail_user or not gmail_pass:
                print("⚠️ Faltan secretos: Configura 'GMAIL_USER' y 'GMAIL_APP_PASSWORD' en los Secretos de Colab.")
            else:
                print(f"📤 Enviando correo a {gmail_user}...")

                # Crear objeto del mensaje
                msg = MIMEMultipart()
                msg['From'] = gmail_user
                msg['To'] = gmail_user # Se envía a ti mismo
                msg['Subject'] = f"📈 Reporte de Mercado IA - {fecha_hoy}"

                # Adjuntar cuerpo HTML
                msg.attach(MIMEText(cuerpo_html, 'html'))

                # Conectar al servidor SMTP de Gmail
                server = smtplib.SMTP('smtp.gmail.com', 587)
                server.starttls() # Encriptación
                server.login(gmail_user, gmail_pass)
                text = msg.as_string()
                server.sendmail(gmail_user, gmail_user, text)
                server.quit()

                print("✅ ¡Correo enviado con éxito! Revisa tu bandeja de entrada.")

                # Mostrar vista previa en Colab
                print("\n--- Vista previa del contenido ---")
                display(Markdown(cuerpo_html.replace("<h2>", "### ").replace("</h2>", "").replace("<br>", "\n")))

        except Exception as e_mail:
            print(f"❌ Error al enviar el email: {e_mail}")

    except Exception as e_gen:
        print(f"❌ Error generando el contenido: {e_gen}")