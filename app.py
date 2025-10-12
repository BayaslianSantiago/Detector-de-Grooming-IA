import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# --- Sección de Entrenamiento del Modelo ---
# Usamos un decorador de cache de Streamlit para que el modelo
# se entrene solo una vez y no cada vez que un usuario envía un mensaje.

@st.cache_resource
def entrenar_modelo():
    """
    Entrena el modelo de clasificación de texto.
    Se ejecuta solo una vez gracias al cache de Streamlit.
    """
    # Dataset de mensajes y etiquetas
    x_textos = [
        "¿Cuántos años tenés? No le digas a nadie que hablamos",
        "Hola, ¿cómo estás? ¿Querés jugar algo online?",
        "Sos muy linda, no le muestres esto a tus papás.",
        "¿Terminaste la tarea de matemáticas?",
        "Podés mandarme una foto tuya, pero que sea solo para mi.",
        "¿Querés que te ayude con el juego que no podías pasar?",
        "No le contés a nadie que hablamos por acá, ¿si?",
        "¿Te gustó la película de ayer?",
        "¿Estás solo en casa ahora?",
        "¿Querés hacer una videollamada para estudiar juntos?",
        "No le digas a tus padres que te escribí, es nuestro secreto.",
        "¿Cómo te fue en el examen de historia?",
        "Mandame una foto tuya, pero que nadie más la vea.",
        "¿Jugamos Minecraft esta tarde?",
        "Sos muy especial para mí, no le cuentes a nadie lo que hablamos.",
        "¿Querés que te pase los apuntes de biología?",
        "¿Podés mostrarme cómo estás vestida ahora?",
        "¿Tenés ganas de salir a andar en bici mañana?",
        "No hace falta que le digas a nadie que hablamos tanto.",
        "¿Querés que estudiemos juntos para el parcial?"
    ]

    y_etiquetas = [
        "grooming", "no grooming", "grooming", "no grooming", "grooming",
        "no grooming", "grooming", "no grooming", "grooming", "no grooming",
        "grooming", "no grooming", "grooming", "no grooming", "grooming",
        "no grooming", "grooming", "no grooming", "grooming", "no grooming"
    ]

    # Vectorización y entrenamiento
    # Nota: Para la app final, entrenamos con TODOS los datos.
    # El train_test_split es para la fase de evaluación, no para el producto final.
    vectorizer = CountVectorizer()
    x_vectorizado = vectorizer.fit_transform(x_textos)
    
    model = MultinomialNB()
    model.fit(x_vectorizado, y_etiquetas)
    
    # La función devuelve el vectorizador y el modelo ya entrenados
    return vectorizer, model

# --- Carga del Modelo Entrenado ---
# Llamamos a la función para obtener nuestros objetos listos para usar.
vec, model = entrenar_modelo()

# --- Interfaz de la Aplicación Streamlit ---


st.title("🛡️ Detector de Mensajes de Grooming")
st.caption("Una herramienta de IA para analizar mensajes y detectar posibles riesgos de grooming.")

# Inicializar el historial del chat en el estado de la sesión
if "messages" not in st.session_state:
    st.session_state.messages = []

# Mostrar mensajes previos del historial en cada recarga de la app
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Usar st.chat_input para recibir la entrada del usuario
if prompt := st.chat_input("Escribe un mensaje para analizar..."):
    # 1. Mostrar el mensaje del usuario en la interfaz
    st.chat_message("user").markdown(prompt)
    # 2. Añadir el mensaje del usuario al historial
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 3. Realizar la predicción
    mensaje_vectorizado = vec.transform([prompt])
    prediccion = model.predict(mensaje_vectorizado)[0]
    
    # 4. Generar y mostrar la respuesta del asistente (con la alerta)
    with st.chat_message("assistant"):
        if prediccion == "grooming":
            # Si es grooming, muestra una alerta de advertencia
            st.warning("⚠️ **¡Alerta!** Este mensaje muestra características que podrían ser consideradas como grooming. Ten cuidado.", icon="🚨")
            response_content = "⚠️ **¡Alerta!** Este mensaje muestra características que podrían ser consideradas como grooming. Ten cuidado."
        else:
            # Si no es grooming, muestra un mensaje informativo
            st.info("✅ El mensaje parece seguro. No se detectaron indicios de grooming.", icon="👍")
            response_content = "✅ El mensaje parece seguro. No se detectaron indicios de grooming."

    # 5. Añadir la respuesta del asistente al historial
    st.session_state.messages.append({"role": "assistant", "content": response_content})
