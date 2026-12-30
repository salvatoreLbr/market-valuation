import streamlit as st
from pages.utils import set_sidebar

#: Set page
st.set_page_config(page_title="Non sei loggato")
set_sidebar()

#: Set header and wording
st.header("Non sei loggato")
st.subheader("Effettua il login per poter usufruire dei servizi del sito")

connect_to_login_page = st.button("Vai alla pagina di login")
if connect_to_login_page:
    st.switch_page("pages/0_login.py")
