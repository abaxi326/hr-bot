# To include the knowledge of calendar
# -------------------------------------------------
# -------------------------------------------------
# Import libraries
from pathlib import Path
from dotenv import load_dotenv
import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings.azure_openai import AzureOpenAIEmbeddings
# from langchain_community.vectorstores.faiss import FAISS
from azure.identity import ClientSecretCredential
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.pdf import PyPDFLoader 
from azure.keyvault.secrets import SecretClient
from langchain.chat_models import AzureChatOpenAI
 
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
from langchain.chains.llm import LLMChain
import docx2txt
from langchain.chat_models import AzureChatOpenAI
 
from langchain.embeddings import AzureOpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from library.logger.error_logger import Logger
from langchain.chains.question_answering import load_qa_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from library.response.response_format import ResponseFormat
from langchain_text_splitters import CharacterTextSplitter

from langchain_core.pydantic_v1 import BaseModel, Field, validator
from langchain.output_parsers import PydanticOutputParser
import re
import spacy
from fuzzywuzzy import process
import pandas as pd

load_dotenv()
 
from api.historical_context.history import ConversationManager
from constants import file_paths, location_user

#### HOLIDAY CALENDAR ####
from datetime import datetime, timedelta, timezone
##########################

#### Extract Links ####
from utils.link import extract_links, wrap_links_in_anchor_tags
#######################

TENANT= os.getenv('TENANT')
CLIENT_ID = os.getenv('CLIENT_ID')
CLIENT_SECRET= os.getenv('CLIENT_SECRET')
credential = ClientSecretCredential(TENANT,CLIENT_ID,CLIENT_SECRET)
VAULT_URL= os.getenv('VAULT_URL')
client = SecretClient(vault_url=VAULT_URL, credential=credential)
# openai_key = client.get_secret("DExGenAIGPTKey")
openai_key = "d68d399cc97f4c6a9c06484e4173f629"
 
os.environ["OPENAI_API_TYPE"] = "azure"
# os.environ["OPENAI_API_KEY"] = openai_key.value
os.environ["OPENAI_API_KEY"] = openai_key
os.environ["OPENAI_API_VERSION"] = "2023-07-01-preview"
os.environ["AZURE_OPENAI_ENDPOINT"]=os.getenv('AZURE_OPENAI_ENDPOINT_HR_BOT')
 
# MSGRaph API
import configparser
from configparser import SectionProxy
from azure.identity.aio import ClientSecretCredential
from msgraph import GraphServiceClient
from msgraph.generated.users.users_request_builder import UsersRequestBuilder
import asyncio


#================================== MS GRAPH ============================================================
class Graph:
    settings: SectionProxy
    client_credential: ClientSecretCredential
    app_client: GraphServiceClient

    def __init__(self, config: SectionProxy, log_messages=True):
        self.settings = config
        self.request_log_file = Logger(log_message=log_messages)
        client_id = self.settings['clientId']
        tenant_id = self.settings['tenantId']
        client_secret = self.settings['clientSecret']

        self.client_credential = ClientSecretCredential(tenant_id, client_id, client_secret)
        self.app_client = GraphServiceClient(self.client_credential)

    async def get_details(self, object_id):
        try:
            done = await self.app_client.users.by_user_id(object_id).get()
            self.request_log_file.info(f"MSGraph info accessed successfully, done type: {type(done)}")
            return done
        except Exception as e:
            self.request_log_file.error(f"Error accessing MSGraph info: {e}")
            return None

async def execute(obj_id, graph):
    try:
        users_details = await graph.get_details(obj_id)
        if users_details:
            Logger(log_message=True).info(f"User Details Received: {type(users_details)}")
            return users_details.given_name, users_details.user_principal_name, users_details.office_location, users_details.job_title, users_details.user_principal_name.split('@')[0]
        else:
            Logger(log_message=True).info("User details could not be retrieved.")
            return None
    except Exception as e:
        Logger(log_message=True).error(f"Error executing request: {e}")
        return None

async def main(obj_id):
    config = configparser.ConfigParser()
    config.read(os.path.join(Path(__file__).resolve().parent.parent.parent,"dani2","models","config.cfg"))
    azure_settings = config['azure']

    graph = Graph(azure_settings)
    return await execute(obj_id, graph)

#=============================================================================================================

#========================================= LLM ===============================================================

class LLM:
    def __init__(self, log_messages=True):
        self.request_log_file = Logger(log_message=log_messages)

        # model
        self.model=AzureChatOpenAI(deployment_name="gpt-4", model_name="gpt-4")
        # vector database
        self.vector_db_india = self.process_document_INDIA()
        self.vector_db_nonca = self.process_document_NONCA()
        self.vector_db_ca = self.process_document_CA()
        self.vector_db_france = self.process_document_France()
        self.vector_db_canada = self.process_document_Canada()
        self.vector_db_germany = self.process_document_Germany()
        self.vector_db_switzerland = self.process_document_Switzerland()
        self.vector_db_uk = self.process_document_UK()
        

        # spacy loading english
        self.nlp = spacy.load("en_core_web_sm")

        # # df of corner case 
        # self.ques_df = pd.read_excel(file_paths.QUESTION_EXCEL)

        # # question vector db creation
        # self.vector_db_question = self.question_vectordb()

    def question_vectordb(self):
        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=1000)
        persist_directory = file_paths.QUESTION_VECTORDB
        ques = self.ques_df['Question'].to_list()
        loc = self.ques_df['Location'].to_list()
        metadatas_1 = []
        for idx,text in enumerate(loc):
           metadatas_1.append({"company": text, "idx":idx})
        vector_db_question = Chroma.from_texts(ques, embedding , persist_directory=persist_directory, metadatas = metadatas_1)
        return vector_db_question

    def process_document_INDIA(self):
        file_path = file_paths.INDIA_POLICY
        db_path = file_paths.INDIA_EMBEDDING
        from docx import Document
        doc = Document(file_path)
#================================ PARAGRAPH CHUNKING ==============================================
        # US NONCA
        heading_chunks = []
        current_chunk = []
        heading_1 = None
        heading_2 =None
        heading_3 =None
        heading_4 =None
        heading_5 =None
        current_heading = None

        for paragraph in doc.paragraphs:


            if paragraph.style.name=='List Paragraph' :
                current_chunk.append('BULLET_POINT')
                
            if paragraph.style.name =='Heading 1':
                if current_heading:
                    if len(current_chunk)==0:
                            current_chunk.append(current_heading.strip())
                    else:
                        heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                        current_chunk = []
                    
                heading_1 = paragraph.text.strip()
                # print(paragraph.text)
                current_heading = heading_1
                heading_2 = None

                
            elif paragraph.style.name =="Heading 2":
                # print("Hey", paragraph.text)
                if heading_2:
                    heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                    current_chunk = []
                
                heading_2 = paragraph.text.strip()
                current_heading =heading_1 + ' ' + heading_2

            elif paragraph.style.name =="Heading 3":
                # print("Hey__", paragraph.text)
                if heading_3:
                    heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                    current_chunk = []
                
                heading_3 = paragraph.text.strip()
                current_heading =heading_1 + ' ' + heading_2 + ' '+ heading_3

            elif paragraph.style.name =="Heading 4":
                # print("Hey__yoooo", paragraph.text)
                if heading_4:
                    heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                    current_chunk = []
                
                heading_4 = paragraph.text.strip()
                current_heading =heading_1 + ' ' + heading_2 + ' '+ heading_3+' '+heading_4

            elif paragraph.style.name =="Heading 5":
                # print("Hey__yoooo", paragraph.text)
                if heading_5:
                    heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                    current_chunk = []
                
                heading_5 = paragraph.text.strip()
                current_heading =heading_1 + ' ' + heading_2 + ' '+ heading_3+' '+heading_4 + ' ' + heading_5

            else:
                current_chunk.append(paragraph.text.strip())

        # Append the last chunk
        if current_heading and current_chunk:
            heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))


        # PART 2
        new_chunks = []
        for idx, chunk  in enumerate(heading_chunks):
            if len(chunk)>1500:
                chunk_list = chunk.split('\n')
                chunk_ = chunk_list[1]
                i = 1
                while i < len(chunk_list) - 1:  
                    while (len(chunk_) < 1500 and i < len(chunk_list) - 1): 
                        if chunk_list[i + 1] =='BULLET_POINT':
                            i+=1
                            j = i
                            while(j + 2 <len (chunk_list) and chunk_list[j + 2] =='BULLET_POINT' ):
                                chunk_ += chunk_list[j + 1]
                                j+=2
                            i=j+1
                            chunk_ += chunk_list[i]
                        else:    
                            chunk_ += chunk_list[i + 1]
                            i += 1
                    new_chunks.append(chunk_list[0]+chunk_)
                    chunk_ = '' 
            else:
                new_chunks.append(chunk)
  

        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=30)
        vector_db = Chroma.from_texts(new_chunks, embedding , persist_directory=db_path)

#====================================================================================================


        ###################### Calendar ######################
        # Load the Excel file
        excel_file_path = file_paths.INDIA_CALENDAR_2024
        india_leave_data = pd.read_excel(excel_file_path)

        self.request_log_file.info(f"Holiday calendar data read into a pandas df successfully, type: {type(india_leave_data)}.")

        # Display the data
        # print("\n\n")
        # print(india_leave_data.head())
        # print("\n\n")

        documents = []

        for index, row in india_leave_data.iterrows():
            date_str = row['Date'].strftime('%m-%d-%Y')
            # print(date_str)
            
            if row['Gurugram/Noida'] == 1:
                documents.append({
                    # "country": "India",
                    "location": "Gurugram/Noida",
                    "holiday": row["Holiday"],
                    "date": date_str,
                    "day": row["Day of Week"]
                })
            if row['Bengaluru/Pune'] == 1:
                documents.append({
                    # "country": "India",
                    "location": "Bengaluru/Pune",
                    "holiday": row['Holiday'],
                    "date": date_str,
                    "day": row['Day of Week']
                })
            if row['Hyderabad'] == 1:
                documents.append({
                    # "country": "India",
                    "location": "India Hyderabad",
                    "holiday": row['Holiday'],
                    "date": date_str,
                    "day": row['Day of Week']
                })

        # Display the transformed data
        # print(documents)

        # Index the documents
        ncr_holiday_details = """For India, a holiday depends on the location of an employee. For Gurugram and Noida (also, both Gurgaon and Delhi falls under NCR (National Capital Region)) for the year 2024, holidays are on the same date (month-day-year) and are as follows: """
        pb_holiday_details = """For India, a holiday depends on the location of an employee. For Pune and Bengaluru for the year 2024, holidays are on the same date (month-day-year) and are as follows: """
        hyd_holiday_details = """For India, a holiday depends on the location of an employee. For Hyderabad for the year 2024, holidays are on the same date (month-day-year) and are as follows: """

        for doc in documents:
            if doc['location']=='Gurugram/Noida':
                ncr_text = f"HOLIDAY: {doc['holiday']} on {doc['date']} ({doc['day']})."
                ncr_holiday_details += ncr_text
            elif doc['location']=='Bengaluru/Pune':
                pb_text = f"HOLIDAY: {doc['holiday']} on {doc['date']} ({doc['day']})."
                pb_holiday_details += pb_text
            else:
                hyd_text = f"HOLIDAY: {doc['holiday']} on {doc['date']} ({doc['day']})."
                hyd_holiday_details += hyd_text
        ncr_holiday_details = ncr_holiday_details+" Only the days and names of holidays provided above are recognized as holidays. Any other day is not considered a holiday."
        pb_holiday_details = pb_holiday_details+" Only the days and names of holidays provided above are recognized as holidays. Any other day is not considered a holiday."
        hyd_holiday_details = hyd_holiday_details+" Only the days and names of holidays provided above are recognized as holidays. Any other day is not considered a holiday."

        self.request_log_file.info(f"Lengths of ncr_holiday_details, pb_holiday_details, hyderabad_holiday_details are {len(ncr_holiday_details)}, {len(pb_holiday_details)}, and {len(hyd_holiday_details)} respectively.")
        # for i in [ncr_holiday_details, pb_holiday_details, hyd_holiday_details]:
        #     print("\n\n")
        #     print(len(i))
        #     print(f"Holidays: {i}")
        #     print("\n\n")
        vector_db.add_texts(texts=[ncr_holiday_details, pb_holiday_details, hyd_holiday_details])

        self.request_log_file.info("For India, Holiday details for all three categories of locations are added to vector db successfully.")
        # print("Data indexed successfully in Chroma.")
        ###################################################### 

        return vector_db


    def process_document_CA(self):
        file_path = file_paths.US_POLICY_CA
        db_path = file_paths.CA_EMBEDDING
        loader = Docx2txtLoader(file_path)
        document_text = loader.load()
    
        text_splitter = CharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,)
        
        split_docs = text_splitter.split_documents(document_text)

        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=1000)

        vector_db = Chroma.from_documents(split_docs, embedding , persist_directory=db_path)

        ###################### Calendar ######################
        # Load the Excel file
        excel_file_path = file_paths.US_CALENDAR_2024
        usca_leave_data = pd.read_excel(excel_file_path)

        self.request_log_file.info(f"Holiday calendar data read into a pandas df successfully, type: {type(usca_leave_data)}.")

        # Display the data
        # print("\n\n")
        # print(us_leave_data.head())
        # print("\n\n")

        documents = []

        for index, row in usca_leave_data.iterrows():
            date_str = row['Date'].strftime('%m-%d-%Y')
            # print(date_str)
            
            documents.append({
                # "country": "US",
                "holiday": row["Holiday"],
                "date": date_str,
                "day": row["Day of Week"]
            })

        # Display the transformed data
        # print(documents)

        # Index the documents
        usca_holiday_details = ["/".join([locs for locs in location_user.USCA])][0]
        usca_holiday_details = f"For {usca_holiday_details} for the year 2024, holidays in the date format (month-day-year) are as follows: "
        for doc in documents:
            text = f"HOLIDAY: {doc['holiday']} on {doc['date']} ({doc['day']})."
            usca_holiday_details += text
        usca_holiday_details = usca_holiday_details+" Only the days and names of holidays provided above are recognized as holidays. Any other day is not considered a holiday."
        
        self.request_log_file.info(f"Length of usca_holiday_details is {len(usca_holiday_details)}.")
        # print("\n\n")    
        # print(len(usca_holiday_details))
        # print(f"Holidays: {usca_holiday_details}")
        # print("\n\n")
        vector_db.add_texts(texts=[usca_holiday_details])

        self.request_log_file.info("For USCA Holiday details are added to vector db successfully.")
        # print("Data indexed successfully in Chroma.")
        ######################################################

        return vector_db
    

    def process_document_NONCA(self):
        file_path = file_paths.US_POLICY_NON_CA
        db_path = file_paths.NON_CA_EMBEDDING
        from docx import Document
        doc = Document(file_path)
#================================ PARAGRAPH CHUNKING ==============================================
        # US NONCA
        heading_chunks = []
        current_chunk = []
        heading_1 = None
        heading_2 =None
        heading_3 =None
        heading_4 =None
        heading_5 =None
        current_heading = None

        for paragraph in doc.paragraphs:


            if paragraph.style.name=='List Paragraph' :
                current_chunk.append('BULLET_POINT')
                
            if paragraph.style.name =='Heading 1':
                if current_heading:
                    if len(current_chunk)==0:
                            current_chunk.append(current_heading.strip())
                    else:
                        heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                        current_chunk = []
                    
                heading_1 = paragraph.text.strip()
                # print(paragraph.text)
                current_heading = heading_1
                heading_2 = None

                
            elif paragraph.style.name =="Heading 2":
                # print("Hey", paragraph.text)
                if heading_2:
                    heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                    current_chunk = []
                
                heading_2 = paragraph.text.strip()
                current_heading =heading_1 + ' ' + heading_2

            elif paragraph.style.name =="Heading 3":
                # print("Hey__", paragraph.text)
                if heading_3:
                    heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                    current_chunk = []
                
                heading_3 = paragraph.text.strip()
                current_heading =heading_1 + ' ' + heading_2 + ' '+ heading_3

            elif paragraph.style.name =="Heading 4":
                # print("Hey__yoooo", paragraph.text)
                if heading_4:
                    heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                    current_chunk = []
                
                heading_4 = paragraph.text.strip()
                current_heading =heading_1 + ' ' + heading_2 + ' '+ heading_3+' '+heading_4

            elif paragraph.style.name =="Heading 5":
                # print("Hey__yoooo", paragraph.text)
                if heading_5:
                    heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))
                    current_chunk = []
                
                heading_5 = paragraph.text.strip()
                current_heading =heading_1 + ' ' + heading_2 + ' '+ heading_3+' '+heading_4 + ' ' + heading_5

            else:
                current_chunk.append(paragraph.text.strip())

        # Append the last chunk
        if current_heading and current_chunk:
            heading_chunks.append(current_heading +' \n' +'\n'.join(current_chunk))


        # PART 2
        new_chunks = []
        for idx, chunk  in enumerate(heading_chunks):
            if len(chunk)>1500:
                chunk_list = chunk.split('\n')
                chunk_ = chunk_list[1]
                i = 1
                while i < len(chunk_list) - 1:  
                    while (len(chunk_) < 1500 and i < len(chunk_list) - 1): 
                        if chunk_list[i + 1] =='BULLET_POINT':
                            i+=1
                            j = i
                            while(j + 2 <len (chunk_list) and chunk_list[j + 2] =='BULLET_POINT' ):
                                chunk_ += chunk_list[j + 1]
                                j+=2
                            i=j+1
                            chunk_ += chunk_list[i]
                        else:    
                            chunk_ += chunk_list[i + 1]
                            i += 1
                    new_chunks.append(chunk_list[0]+chunk_)
                    chunk_ = '' 
            else:
                new_chunks.append(chunk)
  

        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=30)
        vector_db = Chroma.from_texts(new_chunks, embedding , persist_directory=db_path)

#====================================================================================================

        ###################### Calendar ######################
        # Load the Excel file
        excel_file_path = file_paths.US_CALENDAR_2024
        usnonca_leave_data = pd.read_excel(excel_file_path)

        self.request_log_file.info(f"Holiday calendar data read into a pandas df successfully, type: {type(usnonca_leave_data)}.")
        # Display the data
        # print("\n\n")
        # print(us_leave_data.head())
        # print("\n\n")

        documents = []

        for index, row in usnonca_leave_data.iterrows():
            date_str = row['Date'].strftime('%m-%d-%Y')
            # print(date_str)
            
            documents.append({
                # "country": "US",
                "holiday": row["Holiday"],
                "date": date_str,
                "day": row["Day of Week"]
            })

        # Display the transformed data
        # print(documents)

        # Index the documents
        usnonca_holiday_details = "America/USA/"+["/".join([locs for locs in location_user.USNONCA])][0]
        usnonca_holiday_details = f"For {usnonca_holiday_details} for the year 2024, holidays in the date format (month-day-year) are as follows: "
        for doc in documents:
            text = f"HOLIDAY: {doc['holiday']} on {doc['date']} ({doc['day']})."
            usnonca_holiday_details += text
        usnonca_holiday_details = usnonca_holiday_details+" Only the days and names of holidays provided above are recognized as holidays. Any other day is not considered a holiday."
        
        self.request_log_file.info(f"Length of usnonca_holiday_details is {len(usnonca_holiday_details)}.")
        # print("\n\n")    
        # print(len(usnonca_holiday_details))
        # print(f"Holidays: {usnonca_holiday_details}")
        # print("\n\n")
        vector_db.add_texts(texts=[usnonca_holiday_details])

        self.request_log_file.info("For USNONCA Holiday details are added to vector db successfully.")
        # print("Data indexed successfully in Chroma.")
        ######################################################

        return vector_db
    

    def process_document_France(self):
        file_path = file_paths.FRANCE_POLICY
        db_path = file_paths.FRANCE_EMBEDDING
        loader = PyPDFLoader(file_path)
        document_text = loader.load()
    
        text_splitter = CharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,)
        
        split_docs = text_splitter.split_documents(document_text)

        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=1000)

        vector_db = Chroma.from_documents(split_docs, embedding , persist_directory=db_path)
        return vector_db
    

    def process_document_Canada(self):
        file_path = file_paths.CANADA_POLICY
        db_path = file_paths.CANADA_EMBEDDING
        loader = PyPDFLoader(file_path)
        document_text = loader.load()
    
        text_splitter = CharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,)
        
        split_docs = text_splitter.split_documents(document_text)
        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=1000)
        vector_db = Chroma.from_documents(split_docs, embedding , persist_directory=db_path)
        return vector_db

    def process_document_Germany(self):
        file_path = file_paths.GERMANY_POLICY
        db_path = file_paths.GERMANY_EMBEDDING
        loader = PyPDFLoader(file_path)
        document_text = loader.load()
    
        text_splitter = CharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,)
        
        split_docs = text_splitter.split_documents(document_text)

        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=1000)

        vector_db = Chroma.from_documents(split_docs, embedding , persist_directory=db_path)
        return vector_db
    

    def process_document_Switzerland(self):
        file_path = file_paths.SWITZERLAND_POLICY
        db_path = file_paths.SWITZERLAND_EMBEDDING
        loader = PyPDFLoader(file_path)
        document_text = loader.load()
    
        text_splitter = CharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,)
        
        split_docs = text_splitter.split_documents(document_text)

        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=1000)

        vector_db = Chroma.from_documents(split_docs, embedding , persist_directory=db_path)
        return vector_db
    

    def process_document_UK(self):
        file_path = file_paths.UK_POLICY
        db_path = file_paths.UK_EMBEDDING
        loader = PyPDFLoader(file_path)
        document_text = loader.load()
    
        text_splitter = CharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,)
        
        split_docs = text_splitter.split_documents(document_text)

        embedding = AzureOpenAIEmbeddings(deployment="text-embedding-ada-002", chunk_size=1000)

        vector_db = Chroma.from_documents(split_docs, embedding , persist_directory=db_path)
        return vector_db

    #==================================================================================================
    # function to make the bot location agnostic 
    def loc_agnos(self, ques, user_location):

        if any(keyword in ques.lower() for keyword in ['us', 'usa', 'US', 'USA']):
            user_location = 'us'
        elif any(keyword in ques.lower() for keyword in ['nj', 'NJ']):
            user_location = 'nj'
 
        else:
            doc = self.nlp(ques)
            loc1=[]
            for token in doc:
                if token.pos_ =="PROPN" or token.pos_=="NOUN":
                    loc1.append(token.text)

            location = ["noida", "nouda", "ggn", "gurgaon", "gurgaonb11", "gurgaon11", 
                "gurgaonb17", "gurugram", "gurugramb11", "pune", "oune", "kharadi",
                "kharadipune", "punekharadi", "hinjewadi", "hinjewadipune", "punehinjewadi",
                    "bengaluru", "bangalore", "bangalore", "hyderabad", "hyd", "thousandoaks", "sanmateo",
                    "Berkeley Heights", "India", "US", "USA", "California", "Canada", "Berkeley", "mateo", "oaks", "Non-California",
                    "jersey", "france", "Germany", "Switzerland", "United Kingdom", "UK","London", "CA", "boston", "chicago", "basel"
                    ]
            
            match = [ process.extractOne(word, location)[0] for word in loc1 ]
            score = [ process.extractOne(word, location)[1] for word in loc1 ]
            final_loc = []
            for loc,value in zip(match,score):
                if value >90:
                    final_loc.append(loc)
            
            if len(final_loc)==1:
                user_location = final_loc[0]

        return user_location
#======================================================================================================

    def execute(self, request, user_loc, user_id):
        service_id = request.environ.get("service_id", None)
        question = request.headers.get("question", "")
        user_id = user_id

# HRBP
#================================== HRBP MAPPING =================================================
        hrbp_mapping_file = file_paths.HRBP_MAPPING
        df = pd.read_csv(hrbp_mapping_file)
        hrbp_firstname = df[df['User/Employee ID']==user_id]['HR Partner  Job Relationships Name'].item().split(',')[1][1:]
        hrbp_secondtname = df[df['User/Employee ID']==user_id]['HR Partner  Job Relationships Name'].item().split(',')[0]
        self.hrbp = hrbp_firstname +' ' +hrbp_secondtname
#==================================================================================================

        if user_loc == None:
           self.user_location = 'us'
        else:
           self.user_location = user_loc
        self.ques_location = self.loc_agnos(question,  self.user_location)
    
        print(self.user_location, self.ques_location)

        
        if self.ques_location.lower().replace(",", "").replace("-", "").replace(" ", "").replace("(", "").replace(")", "") in location_user.INDIA:
            
            vector_db = self.vector_db_india
            source = "Axtria_Leave_Policy_2023_India_v4"
            self.ques_location = "India" # f"{self.ques_location}, India"
            self.holiday_location = "India"

        elif self.ques_location.lower().replace(",", "").replace("-", "").replace(" ", "").replace("(", "").replace(")", "") in location_user.USCA:
            vector_db = self.vector_db_ca
            source = "Employee_Handbook_CA_January_2024_V7"
            self.ques_location = f"{self.ques_location}"
            self.holiday_location = "USCA"
            
        # else:
        elif self.ques_location.lower().replace(",", "").replace("-", "").replace(" ", "").replace("(", "").replace(")", "") in location_user.USNONCA:
            vector_db = self.vector_db_nonca
            source = "Employee_Handbook_Multi-State_(Non-CA)_January_2024_V7"
            self.ques_location = f"{self.ques_location}"
            self.holiday_location = "USNONCA"

        elif self.ques_location.lower().replace(",", "").replace("-", "").replace(" ", "").replace("(", "").replace(")", "") in location_user.FRANCE:
            vector_db = self.vector_db_france
            source = "Axtria_France Leave_Policy"
            self.ques_location = f"{self.ques_location}"
            self.holiday_location = "France"

        elif self.ques_location.lower().replace(",", "").replace("-", "").replace(" ", "").replace("(", "").replace(")", "") in location_user.CANADA:
            vector_db = self.vector_db_canada
            source = "Axtria_Canada_Leave_Policy (V2.0)"
            self.ques_location = f"{self.ques_location}"
            self.holiday_location = "Canada"

        elif self.ques_location.lower().replace(",", "").replace("-", "").replace(" ", "").replace("(", "").replace(")", "") in location_user.GERMANY:
            vector_db = self.vector_db_germany
            source = "Axtria_Germany Leave_Policy"
            self.ques_location = f"{self.ques_location}"
            self.holiday_location = "Germany"

        elif self.ques_location.lower().replace(",", "").replace("-", "").replace(" ", "").replace("(", "").replace(")", "") in location_user.SWITZERLAND:
            vector_db = self.vector_db_switzerland
            source = "Axtria_Switzerland Leave_Policy"
            self.ques_location = f"{self.ques_location}"
            self.holiday_location = "Switzerland"

        elif self.ques_location.lower().replace(",", "").replace("-", "").replace(" ", "").replace("(", "").replace(")", "") in location_user.UK:
            vector_db = self.vector_db_uk
            source = "Axtria_UK Leave_Policy"
            self.ques_location = f"{self.ques_location}"
            self.holiday_location = "UK"

        ############### QUERY PROCESSING #####################
        # because of "what are the leaves in us"
        word_set = {'axtria', 'organization'}
        question = question.lower()
        word_list = re.split(r'[ ,?.]+', question)
        common_words = set(word_list) & word_set
        if common_words:   
            for common_word in common_words:
                question = question.replace(common_word , '')
        ################################### #####################


        flag, error, response = self.get_response(question, vector_db, source, user_id)
        return_response = ResponseFormat.format(
            error=not flag,
            message=error,
            response=response,
            queue_status=False,
            show_response=True,
            service_id=service_id,
            status=200,
        )
        self.request_log_file.info(f"Response Type: {type(return_response)}")
        return return_response
    
    #################### Today's time, date and day ###################
    def get_current_time_zones(self):
        # Get current UTC time as a timezone-aware object
        now_utc = datetime.now(timezone.utc)

        # Define time zone offsets
        ist_offset = timedelta(hours=5, minutes=30)
        est_offset = timedelta(hours=-5)
        pst_offset = timedelta(hours=-8)

        # Convert UTC to respective time zones
        now_ist = now_utc.astimezone(timezone(ist_offset))
        now_est = now_utc.astimezone(timezone(est_offset))
        now_pst = now_utc.astimezone(timezone(pst_offset))

        # Format the times
        time_zones = {
            "UTC": {
                "day": now_utc.strftime("%A"),
                "date": now_utc.strftime("%m-%d-%Y"),
                "time": now_utc.strftime("%H:%M:%S"),
                "date_time": now_utc.strftime("%m-%d-%Y %H:%M:%S")
            },
            "IST": {
                "day": now_ist.strftime("%A"),
                "date": now_ist.strftime("%m-%d-%Y"),
                "time": now_ist.strftime("%H:%M:%S"),
                "date_time": now_ist.strftime("%m-%d-%Y %H:%M:%S")
            },
            "EST": {
                "day": now_est.strftime("%A"),
                "date": now_est.strftime("%m-%d-%Y"),
                "time": now_est.strftime("%H:%M:%S"),
                "date_time": now_est.strftime("%m-%d-%Y %H:%M:%S")
            },
            "PST": {
                "day": now_pst.strftime("%A"),
                "date": now_pst.strftime("%m-%d-%Y"),
                "time": now_pst.strftime("%H:%M:%S"),
                "date_time": now_pst.strftime("%m-%d-%Y %H:%M:%S")
            }
        }

        today_sentence = ""

        self.request_log_file.info(f"Holiday location picked: {self.holiday_location}")

        if self.holiday_location=="India":
            today_sentence = f"Current date is {time_zones['IST']['date']} (month-day-year) and day is {time_zones['IST']['day']} in India IST."
        elif self.holiday_location=="USNONCA":
            today_sentence = f"Current date is {time_zones['EST']['date']} (month-day-year) and day is {time_zones['EST']['day']} in US EST."
        if self.holiday_location=="USCA":
            today_sentence = f"Current date is {time_zones['PST']['date']} (month-day-year) and day is {time_zones['PST']['day']} in US PST."

        self.request_log_file.info(f"Time Zone: {today_sentence}")

        return today_sentence
    ####################################################################

    def get_response(self, user_question:str,vector_db, source, user_id):

        class ans_greeting(BaseModel):
            ans: str = Field(description="answer to the user's question")
            greeting: str = Field(description="True if it is greeting type of question or question is asking about chat history  or when the answer is unclear else False")

        output_parser = PydanticOutputParser(pydantic_object=ans_greeting)
       
        format_instructions = output_parser.get_format_instructions()

        #### Just to check wheter get_current_time_zone() function is working as intended or not
        # holiday_time = self.get_current_time_zones()
        # print("\n\n")
        # print(holiday_time)
        # print("\n\n")
        

        ####################################################

        ####### CHANGES MADE IN THE 12 LINE #############################
 
        prompt_template="""
 
        --------------------
        **SITUATION**
        --------------------
 
        As an expert in HR leave policies of the organization Axtria your task is to provide human-like interaction and assistance regarding HR leave policies for employees
        based only on the data provided to you.
        You should engage users warmly and empathetically, addressing their inquiries with professionalism and understanding.
        {current_date_time_day}
        REMEMBER to ensure that the responses are informative, personalized, and reflective of a caring human resource representative.
 
        --------------------
        CONTEXT
        --------------------
        {context}
 
        You will also be provided historical conversations as questions and their corresponding answers as HISTORY.
 
        --------------------
        HISTORY
        --------------------
        {history}
        --------------------
 
        --------------------
        USER_QUESTION
        --------------------
        {user_question}
        --------------------


        --------------------
        LOCATION
        --------------------
        {location_}
        --------------------
        --------------------
        HRBP_NAME
        --------------------
        {hrbp}
        --------------------

        -------------------
        INSTRUCTIONS
        -------------------
        1. Check whether the HISTORY is relevant to the USER_QUESTION.
           If the HISTORY and USER_QUESTION are semantically similar, give importance to HISTORY while answering.
           If the HISTORY or CONTEXT contains links or URLs, show them in the response as they are without the anchor tags.
        2. In HISTORY give priority to recent question and response. Recent questions and responses are at the start of the HISTORY.
        3. The CONTEXT provided pertains to the LOCATION. While the exact LOCATION may not be explicitly stated 
           in the document, please ensure that responses are tailored to the specified LOCATION,
           addressing any related inquiries as if they were specific to that LOCATION.
        4. If you do not understand USER_QUESTION, do not assume anything rather ask politely to the user to ask USER_QUESTION again
           or ask the user to paraphrase the USER_QUESTION.
        5. Don't make up answer by yourself. If the HISTORY and CONTEXT do not contain information to the USER_QUESTION, do not use
           phrases like "available information doesn't include," "provided information does not contain details," "provided
           information does not include specific details," or "the provided data does not include details," rather say "policy documents
           does not contain specific details" and "for information you may raise a ticket on service now" in a polite way.
           ** But avoid unnecessarily stating "please contact your HRBP, HRBP_NAME" every time. **
           ** Also avoid unnecessarily saying "I am sorry" or "I apologize." **
        6. Answer like a considerate HR assistant without any prefix or wrapper. Do not greet unnecessarily, if the user
           greets then welcome user with warm greetings.
        7. If the USER_QUESTION is greeting type or if the USER_QUESTION is asking about the HISTORY 
           or if the USER_QUESTION is unclear and you need more details to answer the USER_QUESTION, 
           then make the GREETING "TRUE" else "FALSE".
        8. Use the USER_QUESTION, HISTORY and CONTEXT to generate the correct and concise response in warm and polite language.
        9. Please provide the answer directly, assuming you are an HR assistant, without using phrases such as "As per the policy document,"
           "In the policy document," "Policy document mentions," "Policy document has," "As per the document provided," "In the document provided,"
           "Document mentions," or "Document contains."
        
        10. IMPORTANT:
           If the user relates a specific situation but does not ask any questions, then rather than answering,
           listen to the user considerately as in the following example:
           "question: I have a personal problem exigency and have exhausted all leaves under Privilege Leave category including advance PLs."
           "answer: I understand your situation. Do you have any specific questions that I can help you with?"
        11. Refer to the company or organization as Axtria.
        12. User name is USER_NAME. USER_NAME's HR or HRBP name is HRBP_NAME. If USER_QUESTION ask about other user's HRBP respond by "I apologize,
            but I only have information of your HRBP's name, which is HRBP_NAME."
        13. Don't use USER_NAME while answering the question.
        14. {current_date_time_day}
            If LOCATION IS India, holidays depend on the specific cities. Do not provide a generalized answer for India; instead, ask the user for the name of the specific city.
            Do not provide advice regarding holidays for any LOCATION; only give concise and direct responses.

        
        ALWAYS use polite, warm and empathetic language.


        FORMAT_INSTRUCTIONS
        --------------------
        {format_instructions}
        --------------------
 
        """
        similar_docs = vector_db.similarity_search(user_question, k=8)
        # print("%%%%%%%%%%%%%%%%%%%%%%%%%%START%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
        # print(f"Similar Docs: {similar_docs}")
        # print("%%%%%%%%%%%%%%%%%%%%%%%%%%END%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
        context = [" ".join([docs.page_content for docs in similar_docs])][0]
        context = re.sub(r"\n", " ", context)
        # print("\n\n")
        # print(f"Context: {context}")

        print("\n\n")
        print("Similar Chunks: \n")
        for chunk in similar_docs:
            print(chunk)
            print("\n")

        # print("%%%%%%%%%%%%%%%%%%%%%%%%%%START%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
        # print(context)
        # print("%%%%%%%%%%%%%%%%%%%%%%%%%%END%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")

        self.request_log_file.info(f"Context created Type: {type(context)}")
 
        database_name = file_paths.DATABASE_NAME
        # user_id = self.user_id

        print(self.ques_location)

        ##### Current time, date and day depends on the location of the user #####
        current_ = self.get_current_time_zones()
        # print(current_)
        ##########################################################################
 
        if os.path.exists(database_name):
            self.request_log_file.info(f"hrbot_history.db exists")
            db_manager = ConversationManager(database_name=str(database_name), user_id=user_id, user_location=self.user_location)
            conn = db_manager.create_connection()
            if conn:
                self.request_log_file.info(f"Connection to hrbot_history.db established successfully.")
                # Get conversation history
                history = db_manager.question_with_historical_context()
                self.request_log_file.info(f"History Type: {type(history)}")
 
            try:
 
 #============================= HRBP variable added ============================================
                prompt = PromptTemplate(template = prompt_template,input_variables=["history", "context", "user_question", "location_", "hrbp", "current_date_time_day"],partial_variables={"format_instructions": format_instructions})
 
                self.request_log_file.info(f"Prompt Type: {type(prompt)}")
               
                chain = LLMChain(
                llm=self.model,
                prompt=prompt
                )
 
                self.request_log_file.info(f"Chain Type: {type(chain)}")
 
 ##=========================== HRBP NAME VARIABLE ADDED =======================================
                resp=chain.invoke({"history": history, "context": context, "user_question": user_question, "location_": self.ques_location, "hrbp": self.hrbp, "current_date_time_day": current_})
                # print(f"History: {resp['history']}")
                resp_ = resp['text']

                # print("\n", type(resp_), "\n")
                # print("\n", resp_, "\n")
 
                self.request_log_file.info(f"Resp Type: {type(resp)}")

                greeting_ = output_parser.invoke(resp_).greeting
                answer_ = output_parser.invoke(resp_).ans
                # print("\n", type(answer_), "\n")
                # print("\n", answer_, "\n")

                list_of_links = extract_links(answer_)
                answer_ = wrap_links_in_anchor_tags(list_of_links, answer_)
                # print("\nList of links: ",list_of_links,"\n")
                # print("\nLinked Response: ",answer_,"\n")

                if greeting_.lower()=="true":
                    source = ""
 
                # Formatting the response
                resp_1 = {}
                resp_1["question"] = user_question
                ans ={}
                ans["result"] = answer_
                ans["source"] = source
                ans["url"] = ""
                resp_1["answer"] = [ans]
 
                flag = True
                error = ""
 
            except Exception as e:
 
                error = str(e)
                self.request_log_file.info(f"Second error e: {error}")
                print(error)
                flag = False
                resp = {}
 
            # Conversation
            question = user_question
            response_text = ans["result"]
       
      
            # Save the conversation
            db_manager.save_conversation(question, response_text, datetime.now())
            self.request_log_file.info("Conversation saved successfully in hrbot_history.db.")
 
            # Close the database connection
            db_manager.close_connection()  
            self.request_log_file.info("Connection to hrbot_history.db closed successfully.")
 
        else:
            db_manager = ConversationManager(database_name=str(database_name), user_id=user_id, user_location=self.user_location)
            conn = db_manager.create_connection()
            if conn is not None:
                self.request_log_file.info(f"Connection to hrbot_history.db established successfully.")
                db_manager.create_table()
 
            try:
                
                prompt = PromptTemplate(template = prompt_template,input_variables=["history", "context", "user_question", "location_", "hrbp", "current_date_time_day"],partial_variables={"format_instructions": format_instructions})
 
                self.request_log_file.info(f"Prompt Type: {type(prompt)}")
               
                chain = LLMChain(
                llm=self.model,
                prompt=prompt
                )
 
                self.request_log_file.info(f"Chain Type: {type(chain)}")
 
                resp=chain.invoke({"history": "", "context": context, "user_question": user_question, "location_": self.ques_location, "hrbp": self.hrbp, "current_date_time_day": current_})
                # print(f"History: {resp['history']}")
                resp_ = resp['text']

                # print("\n", type(resp_), "\n")
                # print("\n", resp_, "\n")
 
                self.request_log_file.info(f"Resp Type: {type(resp)}")

                greeting_ = output_parser.invoke(resp_).greeting
                answer_ = output_parser.invoke(resp_).ans
                # print("\n", type(answer_), "\n")
                # print("\n", answer_, "\n")

                list_of_links = extract_links(answer_)
                answer_ = wrap_links_in_anchor_tags(list_of_links, answer_)
                # print("\nList of links: ",list_of_links,"\n")
                # print("\nLinked Response: ",answer_,"\n")

                if greeting_.lower()=="true":
                    source = ""
 
                # Formatting the response
                resp_1 = {}
                resp_1["question"] = user_question
                ans ={}
                ans["result"] = answer_
                ans["source"] = source
                ans["url"] = ""
                resp_1["answer"] = [ans]
 
                flag = True
                error = ""
 
            except Exception as e:
 
                error = str(e)
                self.request_log_file.info(f"Second error e: {error}")
                print(error)
                flag = False
                resp = {}
 
            # Conversation
            question = user_question
            response_text = ans["result"]
 
            # Save the conversation
            db_manager.save_conversation(question, response_text, datetime.now())
            self.request_log_file.info("Conversation saved successfully to hrbot_history.db.")
 
            # Close the database connection
            db_manager.close_connection()
            self.request_log_file.info("Connection to hrbot_history.db closed successfully.")

        return flag, error, resp_1
