import json
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import langchain
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings, HuggingFaceInstructEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain import PromptTemplate
from htmlTemplates import css, bot_template, user_template
from langchain.chains import RetrievalQA
from langchain.document_loaders import WebBaseLoader
import pickle
import requests
from bs4 import BeautifulSoup
from langchain.document_loaders.sitemap import SitemapLoader
from langchain.llms import HuggingFaceHub
import nest_asyncio
import os


nest_asyncio.apply()


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text


def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks


def get_vectorstore(text_chunks):
    embeddings = OpenAIEmbeddings()
    # embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore


def extract_link(url):
    link_list = []
    data = ""
    try:
        response = requests.get(url)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            links = soup.find_all('a')
            for link in links:
                href = link.get('href')
                if href.startswith('http'):
                    link_list.append(href)
                    loader = WebBaseLoader(href)
                    loaded_data = loader.load()
                    data += loaded_data[0].page_content + ' '

        return len(link_list), data
    except Exception as e:
        return f"An error occurred: {str(e)}"


def extract_sitemap(url):
    sitemap_data = ''
    sitemap_loader = SitemapLoader(web_path=url)
    docs = sitemap_loader.load()
    for doc in docs:
        sitemap_data += doc.page_content.strip()
    return sitemap_data


def get_conversation_chain(vectorstore, model, temperature, prompt_temp, user_question, formated_hisory):

    llm = ChatOpenAI(model_name=model, temperature=temperature)

    template = f"""{prompt_temp}
            {{context}}
            {{chat_history}}
            Humman: {{question}}
            Assistant:"""
    
    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm,
        retriever=vectorstore.as_retriever(),
        combine_docs_chain_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    output = conversation_chain({"question": user_question, "chat_history":formated_hisory})

    return output


def handle_userinput(user_question):
    response = st.session_state.conversation({'query': user_question})

    st.session_state.chat_history = response['chat_history']
    print("this is respones", response)

    for i, message in enumerate(st.session_state.chat_history):
        if i % 2 == 0:
            st.write(user_template.replace(
                "{{MSG}}", message.content), unsafe_allow_html=True)
        else:
            st.write(bot_template.replace(
                "{{MSG}}", message.content), unsafe_allow_html=True)

def load_data_from_pickle(file_path):
    try:
        with open(file_path, "rb") as file:
            data = pickle.load(file)
        return data
    except FileNotFoundError:
        print("file not found")
        return None  # Handle the case where the file doesn't exist
    except Exception as e:
        print(f"Error loading data from pickle file: {e}")
        return None
    

def save_data_to_pickle(data, file_path):
    try:
        with open(file_path, "wb") as file:
            pickle.dump(data, file)
        return True
    except Exception as e:
        print(f"Error saving data to pickle file: {e}")
        return False


# Function to load user data from a JSON file
def load_user_data():
    try:
        with open("user_data.json", "r") as file:
            user_data = json.load(file)
    except FileNotFoundError:
        user_data = {}
    return user_data

# Function to save user data to a JSON file
def save_user_data(user_data):
    with open("user_data.json", "w") as file:
        json.dump(user_data, file, indent=4)

# Load or initialize user data from JSON
user_data = load_user_data()


def main():
    load_dotenv()

    # User Page
    user_page = st.sidebar.selectbox("Select User Page", ["Manage Users",'sources',"Chat Bot"])


    if user_page == 'sources':
        with st.sidebar:
            st.header("Welcome to the sources Page!")
            st.subheader("you can train your chatbot with your custom sources")
            selected_user = st.selectbox("Select User", [""] + list(user_data.keys()))
            if selected_user:
                st.header(f"Selected User: {selected_user}")
                selected_chatbot = st.selectbox("Select chatbot", [""] + list(user_data[selected_user].keys()))
                if selected_chatbot:
                    st.header(f"Selected chatbot: {selected_chatbot}")
                    st.subheader("Sources")
                    pdf_docs = st.file_uploader("Upload your PDFs here and click on 'Process'", accept_multiple_files=True)
                    
                    link = st.text_input("Crawl", placeholder="https://www.example.com")
                    st.write('This will crawl all the links starting with the URL (not including files on the website).')
                    sitemap_link = st.text_input("Submit Sitemap", placeholder="https://www.example.com/sitemap.xml")
                    text = st.text_area("Text", placeholder='data')
                    if st.button("Process"):
                        with st.spinner("Processing"):
                            raw_text = get_pdf_text(pdf_docs)
                            # get the text chunks
                            text_chunks = get_text_chunks(raw_text)

                            if link:
                                links_length, link_content = extract_link(link)
                                st.write(f"Total links found is {links_length}")
                                link_chunk = get_text_chunks(link_content)
                                text_chunks = text_chunks + link_chunk

                            if sitemap_link:
                                sitemap_content = extract_sitemap(sitemap_link)
                                sitemap_chunk = get_text_chunks(sitemap_content)
                                text_chunks = text_chunks + sitemap_chunk


                            if text:
                                text_chunk = get_text_chunks(text)
                                text_chunks = text_chunks + text_chunk
                            # create vector store
                            vectorstore = get_vectorstore(text_chunks)

                            if not os.path.exists(f"db/{selected_user}"):
                                os.makedirs(f"db/{selected_user}")

                            file_path_save = f"db/{selected_user}/chatbot_{selected_chatbot}.pkl"

                            save_data_to_pickle(vectorstore, file_path_save)
                            st.success("Data updated!")


    if user_page == "Chat Bot":
        st.sidebar.header("Welcome to the Chat-Bot Page!")

        selected_user = st.sidebar.selectbox("Select User", [""] + list(user_data.keys()))

        if selected_user:
            st.sidebar.header(f"Selected User: {selected_user}")
            select_bot = st.sidebar.selectbox("Select chatbot", [""] + list(user_data[selected_user].keys()))
            if select_bot:
                st.sidebar.header(f"Selected chatbot: {select_bot}")
                with st.spinner("Processing"):
                    load_data_path = f"db/{selected_user}/chatbot_{select_bot}.pkl"
                    data_vector = load_data_from_pickle(load_data_path)

                    user_info = user_data[selected_user][select_bot]

                    st.sidebar.subheader("Model")
                    sample_propmt = st.sidebar.text_area("Base prompt (system message)", user_info.get("sample_propmt", ""))
                    if user_info.get("model", "") == 'gpt-4':
                        index_value = 0
                    else:
                        index_value=1

                    model = st.sidebar.selectbox("Model", ["gpt-4", "gpt-3.5-turbo"], index=index_value)

                    if user_info.get("temperature", "") == 0 or user_info.get("temperature", "") == "":
                        temp_value = 0
                    else:
                        temp_value = int(str(user_info.get("temperature", "")).split('.')[1])
                    
                    temperature = st.sidebar.slider("Temperature Value (0 to 9)", 0, 9, value = temp_value)

                    temperature = float(f"0.{temperature}")

                    history = user_info.get("history", "")

                    # Update user data in the dictionary
                    user_info["sample_propmt"] = sample_propmt
                    user_info["model"] = model
                    user_info["temperature"] = temperature

                    # Save data to the JSON file
                    # save_user_data(user_data)

                    st.write(css, unsafe_allow_html=True)
                    st.header("Chat with your custom chatbot :books:")
                    user_question = st.text_input("Ask a questions")

                    if user_question:

                        # conversation = get_conversation_chain(data_vector, model, temperature, sample_propmt)

                        formated_hisory = [tuple(inner_list) for inner_list in history]

                        result = get_conversation_chain(data_vector, model, temperature, sample_propmt, user_question, formated_hisory)

                        user_info["history"] = history + [[result['question'], result['answer']]]                        

                        for message in user_info["history"]:
                            for i, m in enumerate(message):
                                if i % 2 == 0:
                                    st.write(user_template.replace("{{MSG}}", m), unsafe_allow_html=True)
                                else:
                                    st.write(bot_template.replace("{{MSG}}", m), unsafe_allow_html=True)
                                    
                    save_user_data(user_data)



    elif user_page == "Manage Users":
        with st.sidebar:
            option = st.radio("Choose an option", ("Create new user", "Create new chatbot in existing user"))
            if option == 'Create new user':
                st.header("Create a new user")

                new_user_name = st.text_input("Enter User Name:", placeholder="write user name")
                if new_user_name:
                    if new_user_name not in user_data:
                        st.success(f"User {new_user_name} created!")
                        new_cahtbot_name = st.text_input("Enter Your Chat-bot Name:", placeholder="write your bot name")
                        if new_cahtbot_name:
                            user_data[new_user_name] = {new_cahtbot_name:{}}
                            user_data[new_user_name][new_cahtbot_name] = {"sample_propmt": "", "model": "", "temperature": "", 'history':[]}
                            save_user_data(user_data)
                            st.success(f"Chat-bot {new_cahtbot_name} created!")

                            # Update the dropdown options with the new user
                            # selected_user = new_user_name
            if option == 'Create new chatbot in existing user':
                selected_user = st.sidebar.selectbox("Select User", [""] + list(user_data.keys()))
                if selected_user:
                    st.sidebar.header(f"Selected User: {selected_user}")
                    new_cahtbot_name = st.text_input("Enter Your Chat-bot Name:", placeholder="write your bot name")
                    if new_cahtbot_name:
                        user_data[selected_user].update({new_cahtbot_name:{}})
                        user_data[selected_user][new_cahtbot_name] = {"sample_propmt": "", "model": "", "temperature": "", 'history':[]}
                        save_user_data(user_data)
                        st.success(f"Chat-bot {new_cahtbot_name} created!")

    


if __name__ == '__main__':
    main()