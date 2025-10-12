# Proyecto: Detección de Grooming con IA y Chat Interactivo
----
Este proyecto utiliza técnicas de inteligencia artificial y procesamiento de lenguaje natural para detectar posibles casos de grooming en conversaciones.
Implementa un modelo de clasificación de texto capaz de identificar mensajes con indicios de acoso o manipulación hacia menores. 
### Además, incluye un chat interactivo desarrollado en Streamlit, que permite a los usuarios ingresar mensajes de manera segura y recibir retroalimentación inmediata sobre el riesgo de grooming en el contenido.
El proyecto combina tecnologías de:
* NLP
* Machine learning supervisado
* Interfaz intuitiva
### Ofreciendo una herramienta educativa y preventiva que ayuda a concientizar sobre la seguridad en la comunicación digital.

| Función                                  | Descripción                                                                                    | Resultado                     |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------- | ----------------------------- |
| 🧠 **Nivel de riesgo (probabilidad)**    | Muestra la probabilidad de que un mensaje sea grooming con una barra de progreso y porcentaje. | Feedback más preciso.         |
| 📂 **Análisis de conversación completa** | Permite subir archivos `.txt` o `.csv` y analiza línea por línea.                              | Reporte tabular de detección. |
| 🧍‍♂️ **Recursos y ayuda**               | Enlaces a líneas de ayuda y guías oficiales del gobierno argentino.                            | Refuerzo educativo y ético.   |
----
# Funcionamiento del codigo
## Importar Librerias


        import streamlit as st
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        import pandas as pd

Se importan las librerías principales:
- Streamlit: para construir la interfaz interactiva.
- TfidfVectorizer: convierte los textos en vectores numéricos ponderados por frecuencia.
- MultinomialNB: modelo probabilístico Naive Bayes para clasificación de texto.
- Pandas: para manejar archivos y tablas de datos.
  
## Configuración general de la app

        st.set_page_config(
            page_title="Detector de Grooming con IA",
            page_icon="🛡️",
            layout="centered"
        )
Define el título, ícono y disposición de la interfaz de Streamlit.
Luego, se muestra el encabezado principal y una breve descripción del proyecto:

        st.title("🛡️ Detector de Mensajes de Grooming")
        st.caption("Analizá mensajes o conversaciones completas con Inteligencia Artificial...")

## Entrenamiento del modelo

        @st.cache_resource
        def entrenar_modelo():
            ...
            return vectorizador, modelo

Esta función se ejecuta una sola vez, gracias a @st.cache_resource.
Dentro de ella:
- Se definen mensajes de entrenamiento (unos sospechosos, otros normales).
- Se crean sus etiquetas (“grooming” o “no grooming”).
- Se vectorizan los textos con TF-IDF, que mide la relevancia de cada palabra.
- Se entrena un modelo Naive Bayes Multinomial, ideal para clasificación de texto.
Finalmente, devuelve el vectorizador y el modelo ya entrenados.

## Carga del modelo

        vec, model = entrenar_modelo()

Ejecuta la función y guarda el vectorizador (vec) y el modelo (model) en memoria para que estén disponibles en toda la app.

## Selección del modo de análisis

        opcion = st.radio(
            "Seleccioná el modo de análisis:",
            ["💬 Analizar un mensaje", "📂 Analizar una conversación completa"]
        )
        
Permite al usuario elegir si quiere analizar un solo mensaje o una conversación entera.
Esto define el flujo de la aplicación en las siguientes secciones.

# Modo 1 — Análisis de un mensaje

Cuando el usuario elige “Analizar un mensaje”:
1. Se inicializa el historial del chat con st.session_state.messages.
2. Se muestran los mensajes previos con st.chat_message().
3. El usuario escribe un texto en el cuadro de entrada st.chat_input().
4. El mensaje se procesa:
   
        X_input = vec.transform([prompt])
        prediccion = model.predict(X_input)[0]
        probas = model.predict_proba(X_input)[0]

Esto transforma el texto, lo clasifica y obtiene la probabilidad de grooming.

5. Se muestra el resultado:
* Una barra de progreso con el nivel de riesgo.
* Un mensaje de advertencia 🚨 o de seguridad ✅ según el resultado.
6. Se incluyen recursos oficiales de ayuda, con enlaces a la Línea 102 y material del Ministerio.

# Modo 2 — Análisis de una conversación completa
Si el usuario elige “Analizar una conversación completa”:
1. Puede subir un archivo .txt o .csv con los mensajes.
2. El sistema los carga y extrae la lista de textos.
3. Cada línea se analiza con el mismo modelo, generando un DataFrame con:
* El mensaje,
* La predicción (grooming / no grooming),
* La probabilidad correspondiente.
  
        resultados = pd.DataFrame({
            "Mensaje": mensajes,
            "Predicción": predicciones,
            "Probabilidad Grooming": [...]
        })
6. Se muestran los resultados en una tabla interactiva (st.dataframe) junto a estadísticas generales (cantidad de mensajes, casos detectados, barra de progreso).
7. También se añaden enlaces a recursos de ayuda.

     > "🔗 **Recursos de ayuda:**
            - [Línea 102 - Argentina](https://www.argentina.gob.ar/linea-102): atención gratuita y confidencial para niñas, niños y adolescentes.
            - [Guía sobre Grooming del Ministerio de Seguridad](https://www.argentina.gob.ar/seguridad/grooming)"

8. Resultado
El usuario puede usar el sistema de dos formas:
* Analizar un mensaje en tiempo real tipo chat.
* Subir una conversación entera para detectar patrones sospechosos.
En ambos casos, el modelo usa IA y procesamiento de texto para alertar sobre riesgos de grooming.

----

# 🧠 Estructura del dataset
### 1. 🟥 Mensajes de tipo “grooming”
Ejemplos que imitan comportamientos sospechosos:
* Piden fotos privadas o personales.
* Intentan aislar a la víctima (“no le digas a nadie”).
* Buscan establecer confianza o secreto.
* Sugieren contactos fuera de la app, encuentros, o temas sexuales.
* Se disfrazan de amistad o afecto pero con manipulación.

### 2. 🟩 Mensajes “no grooming”
Ejemplos completamente normales:
* Conversaciones de amistad, estudio, juegos, tareas o temas cotidianos.
* Frases comunes sin intención sospechosa.

# Reflexión Final

Este sistema de detección de grooming con inteligencia artificial sirve como **herramienta de apoyo** para identificar posibles riesgos en mensajes y conversaciones, detectando *patrones lingüísticos* asociados a *comportamientos sospechosos*.

Es importante destacar que **la IA no reemplaza la supervisión humana ni la intervención profesional**; su objetivo es actuar como un sistema de alerta temprana, facilitando que padres, educadores y organismos de protección infantil puedan detectar situaciones de riesgo de manera más rápida y eficiente.

El uso responsable y ético de esta tecnología demuestra cómo la inteligencia artificial puede contribuir a la *protección de la infancia en entornos digitales*, complementando, pero nunca sustituyendo, la *acción humana*.
