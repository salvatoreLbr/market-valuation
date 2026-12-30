import streamlit as st
from pages.utils import init_user_page

# Initialize st.session_state.role to None
if "role" not in st.session_state:
    st.session_state.role = None
    st.switch_page("pages/home_page.py")
else:
    if st.session_state.role in ["user", "admin"]:
        init_user_page()
    else:
        st.switch_page("pages/home_page.py")
