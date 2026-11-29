"""Interface Streamlit du chatbot Agentic RAG."""

from __future__ import annotations

import uuid

import streamlit as st

from tp_agentic_ai.agentic_rag import graph

st.set_page_config(page_title="SAV Agentic RAG", page_icon="🛠️")
st.title("Assistant SAV — Agentic RAG")
st.caption("Recherche dans les manuels, evalue la pertinence puis genere une reponse sourcee.")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    image_ref = st.text_input("Reference de l'image (optionnel)", placeholder="img_px200_01")
    if st.button("Nouvelle conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

if prompt := st.chat_input("Decrivez le probleme de votre appareil"):
    st.session_state.history.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Recherche et verification des sources..."):
            result = graph.invoke(
                {
                    "messages": [
                        {"role": role, "content": content}
                        for role, content in st.session_state.history
                    ],
                    "image_ref": image_ref or None,
                },
            )
            answer = result["final_answer"]
        st.markdown(answer)
    st.session_state.history.append(("assistant", answer))
