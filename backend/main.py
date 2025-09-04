# backend/main.py
import os
import psycopg2
import google.generativeai as genai
import requests # New import
import json
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
from typing import Optional, List

# Import the Tool type for function calling
from google.generativeai.types import HarmCategory, HarmBlockThreshold, Tool, FunctionDeclaration

# Security libraries
from passlib.context import CryptContext
from jose import JWTError, jwt

# --- SETUP ---
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- AUTHENTICATION & DATABASE (Keep all existing code from here...) ---

SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = os.getenv("ALGORITHM")
ACCESS_TOKEN_EXPIRE_MINUTES = 60

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

class User(BaseModel):
    id: int
    username: str

class UserInDB(User):
    hashed_password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class Conversation(BaseModel):
    id: int
    title: str

class Message(BaseModel):
    role: str
    content: str

class ConversationHistory(BaseModel):
    messages: List[Message]

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def get_db_connection():
    conn = psycopg2.connect(
        dbname=os.getenv("DB_NAME"), user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASS"), host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT")
    )
    return conn

def get_user(username: str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, hashed_password FROM users WHERE username = %s", (username,))
    user_data = cursor.fetchone()
    cursor.close()
    conn.close()
    if user_data:
        return UserInDB(id=user_data[0], username=user_data[1], hashed_password=user_data[2])
    return None

async def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials", headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = get_user(username)
    if user is None:
        raise credentials_exception
    return user

def add_message_to_history(role: str, content: str, conversation_id: int):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO history (role, content, conversation_id) VALUES (%s, %s, %s)",
        (role, content, conversation_id)
    )
    conn.commit()
    cursor.close()
    conn.close()

# --- FUNCTION CALLING TOOLS (NEW) ---

def get_current_weather(location: str):
    """
    Gets the current weather for a given location.
    """
    api_key = os.getenv("WEATHER_API_KEY")
    base_url = "http://api.openweathermap.org/data/2.5/weather"
    params = {"q": location, "appid": api_key, "units": "metric"}

    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status() # Raises an exception for bad status codes
        data = response.json()

        weather_description = data['weather'][0]['description']
        temperature = data['main']['temp']
        feels_like = data['main']['feels_like']
        city_name = data['name']

        return json.dumps({
            "location": city_name,
            "temperature": f"{temperature}°C",
            "feels_like": f"{feels_like}°C",
            "description": weather_description
        })
    except requests.exceptions.RequestException as e:
        return json.dumps({"error": f"API request failed: {e}"})
    except KeyError:
        return json.dumps({"error": "Could not find weather for that location."})

# Manually define the tool for the Gemini model (old method)
get_weather_func = FunctionDeclaration(
    name="get_current_weather",
    description="Gets the current weather for a given location.",
    parameters={
        "type": "OBJECT",
        "properties": {
            "location": {
                "type": "STRING",
                "description": "The city and state, e.g. San Francisco, CA"
            }
        },
        "required": ["location"]
    }
)

# Initialize the model with the tool
model = genai.GenerativeModel(
    model_name='gemini-1.5-flash',
    tools=[get_weather_func]
)
# --- API ENDPOINTS (MODIFIED /chat) ---

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[int] = None

# ... (Keep /signup, /token, /users/me, and all /conversations endpoints exactly as they are)
@app.post("/signup", response_model=User)
async def signup(form_data: OAuth2PasswordRequestForm = Depends()):
    user_in_db = get_user(form_data.username)
    if user_in_db:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Username already registered")
    hashed_password = get_password_hash(form_data.password)
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO users (username, hashed_password) VALUES (%s, %s) RETURNING id", (form_data.username, hashed_password))
    user_id = cursor.fetchone()[0]
    conn.commit()
    cursor.close()
    conn.close()
    return {"id": user_id, "username": form_data.username}

@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = get_user(form_data.username)
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect username or password", headers={"WWW-Authenticate": "Bearer"})
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(data={"sub": user.username}, expires_delta=access_token_expires)
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/users/me", response_model=User)
async def read_users_me(current_user: User = Depends(get_current_user)):
    return current_user

@app.get("/conversations", response_model=List[Conversation])
async def get_conversations(current_user: User = Depends(get_current_user)):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, title FROM conversations WHERE user_id = %s ORDER BY created_at DESC", (current_user.id,))
    conversations = [{"id": row[0], "title": row[1]} for row in cursor.fetchall()]
    cursor.close()
    conn.close()
    return conversations

@app.get("/conversations/{conversation_id}", response_model=ConversationHistory)
async def get_conversation_history(conversation_id: int, current_user: User = Depends(get_current_user)):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT role, content FROM history WHERE conversation_id = %s ORDER BY timestamp ASC", (conversation_id,))
    messages = [{"role": row[0], "content": row[1]} for row in cursor.fetchall()]
    cursor.close()
    conn.close()
    return {"messages": messages}

@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: int, current_user: User = Depends(get_current_user)):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM conversations WHERE id = %s AND user_id = %s", (conversation_id, current_user.id))
    conn.commit()
    cursor.close()
    conn.close()
    return {"status": "success", "message": "Conversation deleted."}


# UPDATED /chat endpoint with function calling logic
@app.post("/chat")
async def chat_handler(chat_request: ChatRequest, current_user: User = Depends(get_current_user)):
    conversation_id = chat_request.conversation_id
    user_message = chat_request.message

    # If it's a new chat, create a conversation
    if not conversation_id:
        title = user_message[:50]
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO conversations (user_id, title) VALUES (%s, %s) RETURNING id", (current_user.id, title))
        conversation_id = cursor.fetchone()[0]
        conn.commit()
        cursor.close()
        conn.close()

    add_message_to_history('user', user_message, conversation_id)

    # Fetch history and start chat session
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT role, content FROM history WHERE conversation_id = %s ORDER BY timestamp ASC", (conversation_id,))
    history_for_model = [{"role": row[0], "parts": [{"text": row[1]}]} for row in cursor.fetchall()]
    cursor.close()
    conn.close()

    chat_session = model.start_chat(history=history_for_model)

    # Send message to the model
    response = chat_session.send_message(user_message)

    # Check if the model wants to call a function
    if response.parts[0].function_call:
        function_call = response.parts[0].function_call
        function_name = function_call.name
        function_args = function_call.args

        # Call the actual Python function
        if function_name == "get_current_weather":
            function_response_data = get_current_weather(location=function_args['location'])

            # Send the function's result back to the model
            response = chat_session.send_message(
                genai.Part.from_function_response(
                    name=function_name,
                    response={"result": function_response_data}
                )
            )

    bot_message = response.text
    add_message_to_history('model', bot_message, conversation_id)
    return {"response": bot_message, "conversation_id": conversation_id}