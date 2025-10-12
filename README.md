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
*Importar Librerias


        import streamlit as st
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        import pandas as pd

## Se importan las librerías principales:
- Streamlit: para construir la interfaz interactiva.
- TfidfVectorizer: convierte los textos en vectores numéricos ponderados por frecuencia.
- MultinomialNB: modelo probabilístico Naive Bayes para clasificación de texto.
- Pandas: para manejar archivos y tablas de datos.
  
# Configuración general de la app

        st.set_page_config(
            page_title="Detector de Grooming con IA",
            page_icon="🛡️",
            layout="centered"
        )
