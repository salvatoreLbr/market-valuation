import streamlit as st
from pages.utils import set_sidebar

from market_valuation.auth.authorization import authenticate_user, register_user
from market_valuation.db.main import get_db

#: Set page
st.set_page_config(page_title="Registrati")
#: Set sidebar
set_sidebar()

st.header("Registrati")
if st.session_state.get("user_id") is not None:
    st.info("Hai già effettuato l'accesso")
    st.stop()

st.write(
    "Con un account puoi creare le tue liste di azioni preferite e aggiornarne "
    "analisi e segnali quando vuoi."
)
with st.form("sign_up_form"):
    name = st.text_input("Nome", max_chars=100)
    email = st.text_input("Email", max_chars=100)
    password = st.text_input(
        "Password",
        type="password",
        help="Almeno 8 caratteri, con un numero e una lettera maiuscola",
    )
    password_check = st.text_input("Ripeti la password", type="password")
    submitted = st.form_submit_button("Crea account")

if submitted:
    if password != password_check:
        st.warning("Le due password non coincidono")
    else:
        with get_db() as db_session:
            error = register_user(
                db=db_session, name=name, email=email, password=password
            )
            result_obj = (
                authenticate_user(db=db_session, email=email, password=password)
                if error is None
                else None
            )
        if error is not None:
            st.warning(error)
        else:
            st.session_state["user_name"] = result_obj.user_name
            st.session_state["user_id"] = result_obj.user_id
            st.session_state["role"] = result_obj.role
            st.switch_page("pages/3_watchlist.py")
