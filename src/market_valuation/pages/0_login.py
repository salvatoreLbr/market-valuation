import streamlit as st
from pages.utils import set_sidebar

from market_valuation.auth.authorization import LoginStatus, authenticate_user
from market_valuation.db.main import get_db


def login(email: str, password: str) -> None:
    """Authenticate and update the session (redirects as before)."""
    st.session_state["click_login_button"] = False
    with get_db() as db_session:
        result_obj = authenticate_user(db=db_session, email=email, password=password)
    if result_obj.status == LoginStatus.NO_USERS:
        st.switch_page("app.py")
    st.session_state["user_not_exist"] = result_obj.status == LoginStatus.UNKNOWN_EMAIL
    st.session_state["error_psw"] = result_obj.status == LoginStatus.WRONG_PASSWORD
    if result_obj.status != LoginStatus.OK:
        st.session_state["click_login_button"] = True
        st.switch_page("pages/0_login.py")
    st.session_state["user_name"] = result_obj.user_name
    st.session_state["user_id"] = result_obj.user_id
    st.session_state["role"] = result_obj.role
    st.switch_page("app.py")


#: Set page
st.set_page_config(page_title="Login")
set_sidebar()

with st.container():
    _, middle_col, _ = st.columns(3)
    with middle_col:
        st.subheader("Login")
        with st.form("login_form", clear_on_submit=True):
            user_email = st.text_input("Email")
            user_psw = st.text_input("Password", type="password")
            login_button = st.form_submit_button("Entra")
        if login_button:
            login(email=user_email, password=user_psw)
        if "click_login_button" in st.session_state:
            if st.session_state["click_login_button"]:
                if st.session_state["user_not_exist"]:
                    st.warning("L'email inserita è sbagliata")
                elif st.session_state["error_psw"]:
                    st.warning("Password sbagliata")
                else:
                    pass
            else:
                pass
        else:
            pass
