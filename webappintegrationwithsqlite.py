import streamlit as st
from pathlib import Path
import sqlite3

from sqlalchemy import create_engine
from langchain.sql_database import SQLDatabase
from langchain.agents import create_sql_agent
from langchain.agents.agent_types import AgentType
from langchain.agents.agent_toolkits import SQLDatabaseToolkit
from langchain.callbacks.streamlit import StreamlitCallbackHandler
from langchain_groq import ChatGroq


st.set_page_config(page_title="LangChain: Chat with SQL DB", page_icon="🦜")
st.title("LangChain: Chat with SQL DB")

LOCALDB = "USE_LOCALDB"
MYSQL = "USE_MYSQL"

radio_opt = ["Use SQLite 3 Database - student.db", "Connect to your MySQL Database"]

selected_opt = st.sidebar.radio(
    label="Choose the DB which you want to chat with",
    options=radio_opt
)

if radio_opt.index(selected_opt) == 1:
    db_uri = MYSQL
    mysql_host = st.sidebar.text_input("Enter your MySQL Host")
    mysql_username = st.sidebar.text_input("Enter your MySQL username")
    mysql_password = st.sidebar.text_input("Enter your MySQL Password", type="password")
    mysql_database = st.sidebar.text_input("Enter your MySQL Database")
    mysql_port = st.sidebar.text_input("Enter your MySQL Port", value="3306")
else:
    db_uri = LOCALDB

api_key = st.sidebar.text_input("Enter your Groq API Key", type="password")

if not api_key:
    st.info("Please enter your Groq API key")
    st.stop()

llm = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.3-70b-versatile",
    streaming=True
)


@st.cache_resource(ttl="2h")
def configure_db(
    db_uri,
    mysql_host=None,
    mysql_username=None,
    mysql_password=None,
    mysql_database=None,
    mysql_port=None
):
    if db_uri == LOCALDB:
        dbfilepath = (Path(__file__).parent / "student.db").absolute()

        creator = lambda: sqlite3.connect(
            f"file:{dbfilepath}?mode=ro",
            uri=True
        )

        return SQLDatabase(
            create_engine("sqlite:///", creator=creator)
        )

    elif db_uri == MYSQL:
        if not (mysql_host and mysql_username and mysql_password and mysql_database and mysql_port):
            st.error("Please provide all MySQL details")
            st.stop()

        engine = create_engine(
            f"mysql+mysqlconnector://{mysql_username}:{mysql_password}@{mysql_host}:{mysql_port}/{mysql_database}"
        )

        return SQLDatabase(engine)


if db_uri == MYSQL:
    db = configure_db(
        db_uri,
        mysql_host,
        mysql_username,
        mysql_password,
        mysql_database,
        mysql_port
    )
else:
    db = configure_db(db_uri)


toolkit = SQLDatabaseToolkit(db=db, llm=llm)

agent = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)


if "messages" not in st.session_state or st.sidebar.button("Clear Chat"):
    st.session_state["messages"] = [
        {"role": "assistant", "content": "How can I help you?"}
    ]


for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])


user_query = st.chat_input(placeholder="Ask anything from the database")

if user_query:
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )

    st.chat_message("user").write(user_query)

    with st.chat_message("assistant"):
        streamlit_callback = StreamlitCallbackHandler(st.container())

        response = agent.run(
            user_query,
            callbacks=[streamlit_callback]
        )

        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )

        st.write(response)
