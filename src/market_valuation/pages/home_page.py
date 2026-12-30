import streamlit as st
from pages.utils import set_sidebar

#: Set page
st.set_page_config(page_title="Home page")
set_sidebar()

#: For avoiding show label in login page
st.session_state["click_login_button"] = False

# Titolo e introduzione
st.title("📊 Analisi Finanziaria")
st.write(
    """
In questo sito illustriamo i risultati delle analisi finanziarie svolte su un paniere di titoli.  \nVengono effettuate differenti tipologie di analisi: **analisi fondamentale**, **analisi tecnica** e **strategie quantitative**.
"""
)

# Funzionalità per Utenti Non Registrati
st.header("👤 Funzionalità per Utenti Non Registrati")
st.markdown(
    """
Se non sei registrato, puoi:  
- **Esplorare l'elenco di analisi disponibili**: un insieme di azioni per le quali sono già state effettuate analisi aggiornate ad una certa data di riferimento.  
- **Visualizzare gratuitamente i risultati** delle analisi, tra cui valutazioni basate sul metodo DCF, backtesting tecnico e strategie quantitative.
"""
)

# Funzionalità per Utenti Registrati
st.header("🔐 Funzionalità per Utenti Registrati")
st.markdown(
    """
Registrandoti, potrai:  
1. **Creare le tue liste di azioni preferite** e monitorarle nel tempo.  
2. **Aggiornare i segnali** dei preferiti con i parametri di backtesting già salvati.  
3. **Ricalcolare i parametri** delle strategie ripetendo il backtesting.  
4. **Analizzare nuove azioni**: l'analisi viene calcolata quando le aggiungi ai preferiti.
"""
)

# Come Usare l'Applicazione
st.header("📖 Come Usare l'Applicazione")
st.markdown(
    """
1. **Per utenti non registrati**:  
   - Accedi all'elenco delle analisi disponibili dal menu laterale, cliccando sul pulsante 'Mercato' e seleziona un'azione per visualizzare i risultati.  
2. **Per utenti registrati**:  
   - Crea una lista nella pagina 'Watchlist'.  
   - Trova un titolo da 'Cerca azioni' e aggiungilo alla lista.  
   - Aggiorna i segnali o ricalcola i parametri direttamente dalla lista.
"""
)

# Invito all'Azione
st.header("🚀 Inizia Ora!")
st.write(
    """
Esplora le analisi disponibili o registrati per monitorare le tue azioni preferite.  
Semplifica le tue decisioni di investimento grazie alle nostre analisi avanzate.
"""
)
st.divider()
# Footer
st.warning("""
📌 **Nota Bene**: Questa applicazione è uno strumento educativo e non costituisce consulenza finanziaria. Usa le informazioni con giudizio.
""")
