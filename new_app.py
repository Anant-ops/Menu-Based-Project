"""
Unified Streamlit App (Enhanced Final Version)
Sections included:
- HOME (with Anant-project page)
- Python Tasks
- SSH Remote Executor
- Secure File Manager
- Smart_Attendance_System
- AWS Tasks
- AI Business Planner (Streamlit Project)
- Git Tasks
- Docker Tasks
- Kubernetes Tasks (NEW)
- Linux Tasks
- Windows Tasks`

Save as: app.py
Run: streamlit run app.py
"""

import streamlit as st
from streamlit_option_menu import option_menu
from streamlit_lottie import st_lottie
from streamlit_drawable_canvas import st_canvas

import os
import sys
import time
import random
import requests
import shutil
import subprocess
import datetime
import pickle
import json
import sqlite3
import git
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from io import BytesIO
import zipfile
import base64
from dataclasses import dataclass

# Optional libraries (import safely)
try:
    import paramiko
except ImportError:
    paramiko = None

try:
    import pywhatkit
except ImportError:
    pywhatkit = None

try:
    import psutil
except ImportError:
    psutil = None

try:
    from twilio.rest import Client as TwilioClient
except ImportError:
    TwilioClient = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    from fpdf import FPDF
except ImportError:
    FPDF = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    from sklearn.impute import KNNImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
except ImportError:
    KNNImputer = None
    OneHotEncoder = None
    StandardScaler = None
    train_test_split = None
    accuracy_score = None

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, initializers, optimizers
    from tensorflow.keras.datasets import mnist
except ImportError:
    tf = None
    layers = None
    models = None
    initializers = None
    optimizers = None
    mnist = None

# Smart Attendance System imports
try:
    import face_recognition
    import mediapipe as mp
    from PIL import Image
except ImportError:
    face_recognition = None
    mp = None
    Image = None

# AWS imports
try:
    import boto3
    import botocore
    from botocore.exceptions import ClientError
    from pymongo import MongoClient
except ImportError:
    boto3 = None
    botocore = None
    ClientError = None
    MongoClient = None

# Optional: suppress insecure request warnings if urllib3 available
try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except ImportError:
    pass

# ---- App config ----
st.set_page_config(page_title="SmartOps Dashboard", page_icon="🚀", layout="wide")

# ---- Utility functions ----
def load_lottie_url(url: str):
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

def run_docker_command(command: str) -> tuple[bool, str]:
    """Execute Docker command and return success status and output"""
    try:
        result = subprocess.run(command.split(), capture_output=True, text=True, timeout=30)
        return result.returncode == 0, result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except Exception as e:
        return False, str(e)

# ---- Kubernetes Helper Functions ----
def execute_kubectl_command_local(command, working_dir=None):
    """Executes a kubectl command locally and returns stdout and stderr."""
    try:
        result = subprocess.run(
            f"kubectl {command}",
            shell=True,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
            cwd=working_dir
        )
        return result.stdout, result.stderr
    except subprocess.CalledProcessError as e:
        return e.stdout, e.stderr
    except subprocess.TimeoutExpired:
        return "", f"Command timed out after 60 seconds."
    except FileNotFoundError:
        return "", "kubectl command not found. Ensure Kubernetes is installed and kubectl is in your system's PATH."
    except Exception as e:
        return "", f"An unexpected error occurred: {e}"

# ---- AI Business Planner Configuration ----
class Config:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyA1yfBU46SXOxBRSyTlEojYoTEv34F0ThA")
    DATABASE_NAME = "business_planner.db"
    
    CATEGORIES = {
        "Technology & Software": ["AI-powered customer service", "No-code development platform", "Cybersecurity for SMBs"],
        "Healthcare & Medical": ["Telemedicine platform", "AI diagnostic tool", "Mental health app"],
        "Finance & Banking": ["Micro-lending platform", "AI financial advisor", "Crypto payment gateway"],
        "Retail & E-commerce": ["AR try-before-buy", "Sustainable packaging", "Social commerce platform"],
        "AI & Machine Learning": ["No-code AI builder", "AI ethics platform", "Automated ML pipeline"],
        "Sustainability & Green Tech": ["Carbon capture tech", "Circular economy platform", "Green building materials"],
        "Health & Longevity Tech": ["Longevity coaching", "Biomarker tracking", "Anti-aging supplements"],
        "FinTech Innovation": ["DeFi lending platform", "Embedded finance solutions", "Cross-border payments"],
        "Climate Tech": ["Weather prediction AI", "Climate risk assessment", "Carbon offset marketplace"],
        "Space Economy": ["Satellite data analytics", "Space tourism platform", "Asteroid mining tech"]
    }

@dataclass
class BusinessIdea:
    name: str
    description: str
    category: str
    rating: float
    analysis: str

class BusinessPlanner:
    def __init__(self):
        self.init_database()
        self.init_gemini()

    def init_gemini(self):
        """Initialize Gemini AI if available"""
        self.gemini_available = genai is not None
        self.model = None

        if not self.gemini_available:
            return

        try:
            if Config.GEMINI_API_KEY:
                genai.configure(api_key=Config.GEMINI_API_KEY)
                try:
                    self.model = genai.GenerativeModel('gemini-1.5-flash')
                    self.model_name = "Gemini 1.5 Flash"
                except Exception:
                    try:
                        self.model = genai.GenerativeModel('gemini-pro')
                        self.model_name = "Gemini Pro"
                    except Exception:
                        self.model = None
                        self.gemini_available = False
        except Exception:
            self.gemini_available = False

    def init_database(self):
        """Initialize database"""
        conn = sqlite3.connect(Config.DATABASE_NAME)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS business_ideas
            (id INTEGER PRIMARY KEY, name TEXT, description TEXT, 
             category TEXT, rating REAL, analysis TEXT, 
             created_at DATETIME DEFAULT CURRENT_TIMESTAMP)
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_history
            (id INTEGER PRIMARY KEY, user_message TEXT, ai_response TEXT,
             timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)
        ''')
        conn.commit()
        conn.close()

    def analyze_business_idea(self, name: str, description: str, category: str) -> BusinessIdea:
        """Analyze business idea using AI or fallback algorithm"""
        if self.gemini_available and self.model:
            return self.analyze_with_gemini(name, description, category)
        else:
            return self.analyze_with_algorithm(name, description, category)

    def analyze_with_gemini(self, name: str, description: str, category: str) -> BusinessIdea:
        """Analyze business idea using Gemini AI"""
        try:
            prompt = f"""
            Analyze this business idea:
            Name: {name}
            Description: {description}
            Category: {category}
            
            Provide analysis with:
            RATING: [score out of 10]
            ANALYSIS: [detailed analysis with market potential, competitive advantage, feasibility]
            """
            
            response = self.model.generate_content(prompt)
            analysis_text = response.text
            
            # Extract rating
            rating = 7.0
            if "RATING:" in analysis_text:
                try:
                    rating_line = analysis_text.split("RATING:")[1].split("\n")[0]
                    import re
                    rating_match = re.search(r'(\d+(?:\.\d+)?)', rating_line)
                    if rating_match:
                        rating = float(rating_match.group(1))
                        if rating > 10:
                            rating = rating / 10
                except:
                    rating = 7.0
            
            return BusinessIdea(name, description, category, rating, analysis_text)
        except Exception:
            return self.analyze_with_algorithm(name, description, category)

    def analyze_with_algorithm(self, name: str, description: str, category: str) -> BusinessIdea:
        """Fallback analysis algorithm"""
        market_keywords = ["digital", "online", "sustainable", "health", "tech", "ai", "automation"]
        demand_score = sum(1 for keyword in market_keywords if keyword.lower() in description.lower()) / len(market_keywords)
        market_demand_score = min(demand_score * 10, 10)
        
        common_words = ["restaurant", "shop", "store", "service", "consulting"]
        uniqueness_score = 10 - sum(2 for word in common_words if word.lower() in description.lower())
        uniqueness_score = max(uniqueness_score, 1)
        
        complexity_indicators = ["ai", "blockchain", "biotech", "pharmaceutical", "aerospace"]
        feasibility_score = 8 - sum(1.5 for indicator in complexity_indicators if indicator.lower() in description.lower())
        feasibility_score = max(feasibility_score, 1)
        
        overall_rating = (market_demand_score + uniqueness_score + feasibility_score) / 3
        
        analysis = f"""
        ## 🚀 Business Analysis for {name}
        
        **Category**: {category}
        **Overall Rating**: {overall_rating:.1f}/10
        
        ### 📊 Market Potential
        {'🌟 High market demand detected' if market_demand_score > 7 else '⚡ Moderate market demand' if market_demand_score > 4 else '🔄 Lower market demand'}
        
        ### 💡 Competitive Advantage
        {'🌟 Highly unique concept' if uniqueness_score > 7 else '⚡ Moderately unique' if uniqueness_score > 4 else '🔄 Common business type'}
        
        ### ⚙ Implementation Feasibility
        {'🌟 Highly feasible' if feasibility_score > 7 else '⚡ Moderately complex' if feasibility_score > 4 else '🔄 High complexity'}
        
        ### 🎯 Recommendations:
        - Focus on digital marketing strategies
        - Consider partnerships in the {category.lower()} industry
        - Develop a minimum viable product (MVP) first
        - Research local regulations and requirements
        """
        
        return BusinessIdea(name, description, category, overall_rating, analysis)

    def chat_with_ai(self, message: str) -> str:
        """Chat using AI or fallback responses"""
        if self.gemini_available and self.model:
            try:
                prompt = f"""
                You are an expert business consultant. Answer this question: {message}
                Provide helpful, specific, and actionable business advice.
                """
                response = self.model.generate_content(prompt)
                self.save_chat_history(message, response.text)
                return response.text
            except Exception:
                pass
        
        # Fallback responses
        message_lower = message.lower()
        
        if any(keyword in message_lower for keyword in ["startup ideas", "business ideas"]):
            categories = list(Config.CATEGORIES.keys())
            selected_ideas = []
            for category in random.sample(categories, min(3, len(categories))):
                ideas = Config.CATEGORIES[category]
                if ideas:
                    selected_ideas.append((category, random.choice(ideas)))
            
            response = "💡 **Trending Startup Ideas:**\n\n"
            for category, idea in selected_ideas:
                response += f"• **{idea}** ({category})\n"
            
            response += "\n🎯 **How to Choose:**\n"
            response += "1. Pick something you're passionate about\n"
            response += "2. Ensure there's market demand\n"
            response += "3. Analyze competition\n"
            response += "4. Consider your resources\n"
            
            return response
        
        elif any(keyword in message_lower for keyword in ["funding", "investment"]):
            return """
            💰 **Funding Guide:**
            
            **Traditional Sources:**
            • Angel Investors: $25K-$1M for early-stage
            • Venture Capital: $1M-$100M+ for high-growth
            • Bank Loans: Traditional financing option
            • Crowdfunding: Consumer products with compelling story
            
            **Preparation:**
            ✅ Solid business plan
            ✅ Market research
            ✅ MVP or prototype
            ✅ Strong team
            ✅ Clear use of funds
            """
        
        else:
            return """
            🚀 **AI Business Planner**
            
            I can help with:
            • Startup Ideas: 10+ categories with curated concepts
            • Business Analysis: Comprehensive idea evaluation
            • Funding Guidance: Investment sources and strategies
            • Market Research: Industry trends and opportunities
            
            Try asking: "Show me startup ideas" or "How to fund a startup?"
            """

    def save_chat_history(self, user_message: str, ai_response: str):
        """Save chat interaction to database"""
        try:
            conn = sqlite3.connect(Config.DATABASE_NAME)
            cursor = conn.cursor()
            cursor.execute("INSERT INTO chat_history (user_message, ai_response) VALUES (?, ?)",
                         (user_message, ai_response))
            conn.commit()
            conn.close()
        except Exception:
            pass

    def save_business_idea(self, idea: BusinessIdea):
        """Save to database"""
        try:
            conn = sqlite3.connect(Config.DATABASE_NAME)
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO business_ideas (name, description, category, rating, analysis) VALUES (?, ?, ?, ?, ?)",
                (idea.name, idea.description, idea.category, idea.rating, idea.analysis)
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    def get_business_ideas(self):
        """Get all business ideas"""
        try:
            conn = sqlite3.connect(Config.DATABASE_NAME)
            df = pd.read_sql_query("SELECT * FROM business_ideas ORDER BY created_at DESC", conn)
            conn.close()
            return df
        except Exception:
            return pd.DataFrame()

# ---- Smart Attendance System Class (FIXED) ----
class AttendanceSystem:
    """Main class for the attendance tracking system"""
    
    def __init__(self):
        """Initialize the attendance system"""
        self.setup_directories()
        self.load_known_faces()
        self.setup_mediapipe()
        
    def setup_directories(self):
        """Create necessary directories if they don't exist"""
        os.makedirs("student_images", exist_ok=True)
        os.makedirs("attendance_data", exist_ok=True)
        
    def setup_mediapipe(self):
        """Initialize MediaPipe hands detection"""
        if mp:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_drawing = mp.solutions.drawing_utils
        
    def load_known_faces(self):
        """Load known faces from the database"""
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_ids = []
        
        if os.path.exists("face_encodings.pkl"):
            try:
                with open("face_encodings.pkl", "rb") as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data.get("encodings", [])
                    self.known_face_names = data.get("names", [])
                    self.known_face_ids = data.get("ids", [])
            except Exception as e:
                st.error(f"Error loading face encodings: {str(e)}")
                
    def save_known_faces(self):
        """Save known faces to the database"""
        try:
            data = {
                "encodings": self.known_face_encodings,
                "names": self.known_face_names,
                "ids": self.known_face_ids
            }
            with open("face_encodings.pkl", "wb") as f:
                pickle.dump(data, f)
            return True
        except Exception as e:
            st.error(f"Error saving face encodings: {str(e)}")
            return False
            
    def add_student(self, name, student_id, image):
        """Add a new student to the database"""
        try:
            # Convert PIL image to numpy array
            img_array = np.array(image)
            
            # Get face encoding
            face_encodings = face_recognition.face_encodings(img_array)
            
            if len(face_encodings) == 0:
                return False, "No face detected in the image"
                
            if len(face_encodings) > 1:
                return False, "Multiple faces detected. Please use an image with only one face"
                
            # Check if student ID already exists
            if student_id in self.known_face_ids:
                return False, "Student ID already exists"
                
            # Add to known faces
            self.known_face_encodings.append(face_encodings[0])
            self.known_face_names.append(name)
            self.known_face_ids.append(student_id)
            
            # Save image
            image_path = f"student_images/{student_id}_{name.replace(' ', '_')}.jpg"
            image.save(image_path)
            
            # Save encodings
            if self.save_known_faces():
                return True, "Student added successfully"
            else:
                return False, "Error saving student data"
                
        except Exception as e:
            return False, f"Error adding student: {str(e)}"
            
    def recognize_face(self, frame):
        """Recognize face in the given frame"""
        try:
            # Find face locations and encodings
            face_locations = face_recognition.face_locations(frame)
            face_encodings = face_recognition.face_encodings(frame, face_locations)
            
            for face_encoding, face_location in zip(face_encodings, face_locations):
                # Compare with known faces
                matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=0.6)
                face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                
                if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    
                    if matches[best_match_index] and face_distances[best_match_index] < 0.6:
                        name = self.known_face_names[best_match_index]
                        student_id = self.known_face_ids[best_match_index]
                        confidence = 1 - face_distances[best_match_index]
                        
                        # Draw rectangle around face
                        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                        cv2.putText(frame, f"{name} ({confidence:.2f})", (left, top - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        
                        return frame, True, name, student_id, confidence
                        
            return frame, False, None, None, 0
            
        except Exception as e:
            st.error(f"Error in face recognition: {str(e)}")
            return frame, False, None, None, 0
            
    def count_fingers(self, landmarks):
        """Count the number of fingers raised"""
        try:
            # Finger tip and pip landmarks
            finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
            finger_pips = [3, 6, 10, 14, 18]
            
            fingers_up = 0
            
            # Thumb (different logic due to its orientation)
            if landmarks[finger_tips[0]].x > landmarks[finger_pips[0]].x:
                fingers_up += 1
                
            # Other fingers
            for i in range(1, 5):
                if landmarks[finger_tips[i]].y < landmarks[finger_pips[i]].y:
                    fingers_up += 1
                    
            return fingers_up
            
        except Exception as e:
            return 0
            
    def detect_hand_gesture(self, frame):
        """Detect hand gesture in the frame"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            gesture_detected = False
            finger_count = 0
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks
                    self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Count fingers
                    finger_count = self.count_fingers(hand_landmarks.landmark)
                    
                    if finger_count in [1, 2]:  # Accept 1 or 2 fingers
                        gesture_detected = True
                        
                    # Display finger count
                    cv2.putText(frame, f"Fingers: {finger_count}", (10, 50), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                              
            return frame, gesture_detected, finger_count
            
        except Exception as e:
            st.error(f"Error in gesture detection: {str(e)}")
            return frame, False, 0
            
    def mark_attendance(self, name, student_id, gesture_count=0):
        """Mark attendance for a student with improved error handling"""
        try:
            current_time = datetime.datetime.now()
            date_str = current_time.strftime("%Y-%m-%d")
            time_str = current_time.strftime("%H:%M:%S")
            
            # Create attendance record
            attendance_record = {
                "Student_Name": name,
                "Student_ID": student_id,
                "Date": date_str,
                "Time": time_str,
                "Gesture_Used": f"{gesture_count} finger(s)" if gesture_count > 0 else "Face Recognition",
                "Status": "Present"
            }
            
            # Ensure attendance_data directory exists
            os.makedirs("attendance_data", exist_ok=True)
            attendance_file = "attendance_data/attendance.xlsx"
            
            # Load existing attendance data with proper error handling
            df_existing = pd.DataFrame()
            if os.path.exists(attendance_file):
                try:
                    # Try to read the existing Excel file
                    df_existing = pd.read_excel(attendance_file, engine='openpyxl')
                    
                    # Validate the DataFrame structure
                    required_columns = ["Student_Name", "Student_ID", "Date", "Time", "Status"]
                    if not all(col in df_existing.columns for col in required_columns):
                        st.warning("Excel file structure is invalid. Creating new file...")
                        df_existing = pd.DataFrame()
                        
                except Exception as e:
                    st.warning(f"Could not read existing Excel file ({str(e)}). Creating new file...")
                    # Backup the corrupted file
                    if os.path.exists(attendance_file):
                        backup_name = f"attendance_data/attendance_backup_{int(time.time())}.xlsx"
                        try:
                            shutil.copy2(attendance_file, backup_name)
                            st.info(f"Corrupted file backed up as: {backup_name}")
                        except:
                            pass
                    df_existing = pd.DataFrame()
            
            # Check if already marked today
            if not df_existing.empty:
                today_records = df_existing[
                    (df_existing["Student_ID"].astype(str) == str(student_id)) & 
                    (df_existing["Date"].astype(str) == date_str)
                ]
                if not today_records.empty:
                    return False, "Attendance already marked for today"
            
            # Add new record
            new_df = pd.DataFrame([attendance_record])
            if not df_existing.empty:
                df_final = pd.concat([df_existing, new_df], ignore_index=True)
            else:
                df_final = new_df
            
            # Save to Excel with proper error handling
            try:
                # Create a temporary file first
                temp_file = attendance_file + ".tmp"
                df_final.to_excel(temp_file, index=False, engine='openpyxl')
                
                # If successful, replace the original file
                if os.path.exists(attendance_file):
                    os.remove(attendance_file)
                os.rename(temp_file, attendance_file)
                
                return True, "Attendance marked successfully"
                
            except Exception as e:
                # Clean up temp file if it exists
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                return False, f"Error saving attendance: {str(e)}"
                
        except Exception as e:
            return False, f"Error marking attendance: {str(e)}"

    def get_attendance_data(self):
        """Get attendance data with improved error handling"""
        try:
            attendance_file = "attendance_data/attendance.xlsx"
            
            if not os.path.exists(attendance_file):
                # Return empty DataFrame with proper structure
                return pd.DataFrame(columns=["Student_Name", "Student_ID", "Date", "Time", "Gesture_Used", "Status"])
            
            # Check if file is empty
            if os.path.getsize(attendance_file) == 0:
                st.warning("Attendance file is empty. Creating new structure...")
                return pd.DataFrame(columns=["Student_Name", "Student_ID", "Date", "Time", "Gesture_Used", "Status"])
            
            try:
                # Try to read with openpyxl engine
                df = pd.read_excel(attendance_file, engine='openpyxl')
                
                # Validate DataFrame structure
                required_columns = ["Student_Name", "Student_ID", "Date", "Time", "Status"]
                if df.empty or not all(col in df.columns for col in required_columns):
                    st.warning("Invalid file structure detected. Resetting attendance data...")
                    return pd.DataFrame(columns=["Student_Name", "Student_ID", "Date", "Time", "Gesture_Used", "Status"])
                
                return df
                
            except Exception as e:
                st.error(f"Error reading Excel file: {str(e)}")
                
                # Try to backup and reset
                try:
                    backup_name = f"attendance_data/corrupted_backup_{int(time.time())}.xlsx"
                    shutil.copy2(attendance_file, backup_name)
                    st.info(f"Corrupted file backed up as: {backup_name}")
                    
                    # Remove corrupted file
                    os.remove(attendance_file)
                    st.info("Corrupted file removed. Please try again.")
                    
                except Exception as backup_error:
                    st.error(f"Could not backup corrupted file: {backup_error}")
                
                return pd.DataFrame(columns=["Student_Name", "Student_ID", "Date", "Time", "Gesture_Used", "Status"])
                
        except Exception as e:
            st.error(f"Unexpected error loading attendance data: {str(e)}")
            return pd.DataFrame(columns=["Student_Name", "Student_ID", "Date", "Time", "Gesture_Used", "Status"])

    def get_attendance_stats(self, df):
        """Get attendance statistics with error handling"""
        try:
            if df.empty:
                return {"total_records": 0, "unique_students": 0, "today_attendance": 0}
            
            today = datetime.datetime.now().strftime("%Y-%m-%d")
            
            # Convert columns to string for comparison
            df_copy = df.copy()
            df_copy["Date"] = df_copy["Date"].astype(str)
            df_copy["Student_ID"] = df_copy["Student_ID"].astype(str)
            
            stats = {
                "total_records": len(df_copy),
                "unique_students": df_copy["Student_ID"].nunique(),
                "today_attendance": len(df_copy[df_copy["Date"] == today])
            }
            
            return stats
            
        except Exception as e:
            st.error(f"Error calculating stats: {str(e)}")
            return {"total_records": 0, "unique_students": 0, "today_attendance": 0}

    def reset_attendance_data(self):
        """Reset attendance data - utility function"""
        try:
            attendance_file = "attendance_data/attendance.xlsx"
            if os.path.exists(attendance_file):
                # Create backup before reset
                backup_name = f"attendance_data/reset_backup_{int(time.time())}.xlsx"
                shutil.copy2(attendance_file, backup_name)
                os.remove(attendance_file)
                return True, f"Attendance data reset. Backup saved as: {backup_name}"
            else:
                return True, "No attendance data to reset"
        except Exception as e:
            return False, f"Error resetting data: {str(e)}"

# ---- AWS Utility functions ----
def boto3_client(service, region):
    if boto3:
        return boto3.client(service, region_name=region)
    return None

def boto3_resource(service, region):
    if boto3:
        return boto3.resource(service, region_name=region)
    return None

# ---- Git Functions ----
def push_to_existing_github_repo(folder_path, github_repo_name, token, username, file_name, commit_message):
    try:
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            st.info(f"📁 Folder created at: {folder_path}")

        destination_file = os.path.join(folder_path, file_name)
        if os.path.exists(file_name):
            os.rename(file_name, destination_file)

        repo = git.Repo.init(folder_path)
        repo.index.add([destination_file])
        repo.index.commit(commit_message)

        remote_url = f"https://{token}@github.com/{username}/{github_repo_name}.git"
        if 'origin' in repo.remotes:
            repo.delete_remote('origin')
        origin = repo.create_remote('origin', remote_url)
        origin.push(refspec='master:master')
        
        st.success("🚀 File pushed to GitHub successfully!")
    except Exception as e:
        st.error(f"❌ Error: {e}")

def run_git_workflow(folder_path, repo_name, github_user, github_token):
    original_cwd = os.getcwd()
    
    def run_cmd(cmd, cwd=folder_path, check=True, timeout=20):
        st.write(f"▶ Running: {' '.join(cmd)}")
        try:
            result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=check, timeout=timeout)
            if result.stdout.strip():
                st.write(result.stdout)
            return result.stdout.strip()
        except subprocess.TimeoutExpired:
            st.error(f"⏳ Timeout: {' '.join(cmd)}")
            raise
        except subprocess.CalledProcessError as e:
            st.error(f"❌ Command failed: {e}")
            if not check:
                return ""
            raise

    try:
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            st.success(f"📁 Folder created at: {folder_path}")

        repo_url = f"https://{github_user}:{github_token}@github.com/{github_user}/{repo_name}.git"

        # Check if folder is a git repo
        is_git_repo = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=folder_path, capture_output=True, text=True
        ).returncode == 0

        if not is_git_repo:
            if os.listdir(folder_path):
                st.warning("⚠️ Folder not empty. Clearing before clone...")
                shutil.rmtree(folder_path)
                os.makedirs(folder_path)
            run_cmd(["git", "clone", repo_url, "."], timeout=40)
            st.success("✅ Repository cloned successfully.")
        else:
            st.info("📌 Git repo detected — pulling latest changes.")
            run_cmd(["git", "pull"], check=False)

        # Create feature branch and make changes
        run_cmd(["git", "checkout", "-b", "feature1"], check=False)
        
        file_path = os.path.join(folder_path, "demo.txt")
        with open(file_path, "a") as f:
            f.write("This is a new change in feature1 branch.\n")

        run_cmd(["git", "add", "."])
        run_cmd(["git", "commit", "-m", "Added changes in feature1"], check=False)
        run_cmd(["git", "push", "-u", "origin", "feature1"], check=False)

        # Merge into main
        run_cmd(["git", "checkout", "main"], check=False)
        run_cmd(["git", "merge", "feature1", "--no-ff"], check=False)
        run_cmd(["git", "push"], check=False)
        
        st.success("✅ Git workflow completed successfully!")

    except Exception as e:
        st.error(f"❌ Error: {e}")
    finally:
        os.chdir(original_cwd)

# ---- Docker Functions ----
def get_containers():
    try:
        result = subprocess.run(['docker', 'ps', '-a', '--format', 'json'], 
                              capture_output=True, text=True)
        containers = []
        for line in result.stdout.strip().split('\n'):
            if line:
                try:
                    containers.append(json.loads(line))
                except:
                    pass
        return containers
    except:
        return []

def get_images():
    try:
        result = subprocess.run(['docker', 'images', '--format', 'json'], 
                              capture_output=True, text=True)
        images = []
        for line in result.stdout.strip().split('\n'):
            if line:
                try:
                    images.append(json.loads(line))
                except:
                    pass
        return images
    except:
        return []

# ---- Kubernetes Task Functions ----
def display_k8s_cluster_overview_tasks_content():
    st.subheader("Cluster Overview Tasks")
    st.info("Retrieve general information about the Kubernetes cluster.")

    # 1
    if st.button("Get Nodes (kubectl get nodes)"):
        output, error = execute_kubectl_command_local("get nodes -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 2
    node_name_desc = st.text_input("Node Name to Describe", key="k8s_node_desc")
    if st.button("Describe Node (kubectl describe node)"):
        if node_name_desc:
            output, error = execute_kubectl_command_local(f"describe node {node_name_desc}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a node name.")
    
    # 3
    if st.button("Get Cluster Info (kubectl cluster-info)"):
        output, error = execute_kubectl_command_local("cluster-info")
        if output: st.code(output)
        if error: st.error(error)

    # 4
    if st.button("Get Kubernetes Version (kubectl version --short)"):
        output, error = execute_kubectl_command_local("version --short")
        if output: st.code(output)
        if error: st.error(error)

    # 5
    if st.button("Get All Namespaces (kubectl get namespaces)"):
        output, error = execute_kubectl_command_local("get namespaces")
        if output: st.code(output)
        if error: st.error(error)

    # 6
    namespace_name_switch = st.text_input("Namespace to Switch To", key="k8s_namespace_switch")
    if st.button("Switch to Namespace (kubectl config set-context)"):
        if namespace_name_switch:
            output, error = execute_kubectl_command_local(f"config set-context --current --namespace={namespace_name_switch}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Context switched to namespace '{namespace_name_switch}'.")
        else: st.warning("Please enter a namespace name.")

    # 7
    if st.button("Get Current Context (kubectl config current-context)"):
        output, error = execute_kubectl_command_local("config current-context")
        if output: st.code(output)
        if error: st.error(error)

    # 8
    if st.button("List All Contexts (kubectl config get-contexts)"):
        output, error = execute_kubectl_command_local("config get-contexts")
        if output: st.code(output)
        if error: st.error(error)

    # 9
    if st.button("Get Cluster Role Bindings (kubectl get clusterrolebindings)"):
        output, error = execute_kubectl_command_local("get clusterrolebindings")
        if output: st.code(output)
        if error: st.error(error)

    # 10
    if st.button("Get Component Status (kubectl get componentstatuses)"):
        output, error = execute_kubectl_command_local("get componentstatuses")
        if output: st.code(output)
        if error: st.error(error)

    # 11
    if st.button("List API Resources (kubectl api-resources)"):
        output, error = execute_kubectl_command_local("api-resources")
        if output: st.code(output)
        if error: st.error(error)
        
    st.markdown("---")
    st.write("### Node Operations")
    node_name_cordon = st.text_input("Node Name to Cordon/Uncordon", key="k8s_node_cordon_name")
    # 12
    if st.button("Cordon Node"):
        if node_name_cordon:
            st.warning(f"This will mark node '{node_name_cordon}' as unschedulable.")
            output, error = execute_kubectl_command_local(f"cordon {node_name_cordon}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Node '{node_name_cordon}' cordoned.")
        else: st.warning("Please enter a node name.")
    # 13
    if st.button("Uncordon Node"):
        if node_name_cordon:
            st.info(f"This will mark node '{node_name_cordon}' as schedulable.")
            output, error = execute_kubectl_command_local(f"uncordon {node_name_cordon}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Node '{node_name_cordon}' uncordoned.")
        else: st.warning("Please enter a node name.")

    # 14
    node_name_drain = st.text_input("Node Name to Drain", key="k8s_node_drain_name")
    if st.button("Drain Node"):
        if node_name_drain:
            st.warning(f"This will drain node '{node_name_drain}', evicting all pods. Use with extreme caution. Requires --ignore-daemonsets --delete-emptydir-data flags usually.")
            if st.checkbox(f"Confirm drain node {node_name_drain}", key=f"confirm_drain_node_{node_name_drain}"):
                output, error = execute_kubectl_command_local(f"drain {node_name_drain} --ignore-daemonsets --delete-emptydir-data --force")
                if output: st.code(output)
                if error: st.error(error)
                if not error: st.success(f"Node '{node_name_drain}' drained (may not succeed without correct flags/permissions).")
        else: st.warning("Please enter a node name.")

def display_k8s_workloads_tasks_content():
    st.subheader("Workloads Management Tasks")
    st.info("Manage Pods, Deployments, StatefulSets, DaemonSets, and ReplicaSets.")

    # Pods
    # 15
    if st.button("Get Pods (kubectl get pods)"):
        output, error = execute_kubectl_command_local("get pods -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 16
    pod_name_desc = st.text_input("Pod Name to Describe", key="k8s_pod_desc_name")
    if st.button("Describe Pod (kubectl describe pod)"):
        if pod_name_desc:
            output, error = execute_kubectl_command_local(f"describe pod {pod_name_desc}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a pod name.")

    # 17
    pod_name_logs = st.text_input("Pod Name for Logs", key="k8s_pod_logs_name")
    if st.button("Get Pod Logs (kubectl logs)"):
        if pod_name_logs:
            output, error = execute_kubectl_command_local(f"logs {pod_name_logs}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a pod name.")
        
    # 18
    pod_name_exec = st.text_input("Pod Name for Exec", key="k8s_pod_exec_name")
    exec_command = st.text_input("Command to Execute in Pod (e.g., ls -l /)", key="k8s_exec_cmd")
    if st.button("Exec Command in Pod (kubectl exec)"):
        if pod_name_exec and exec_command:
            output, error = execute_kubectl_command_local(f"exec {pod_name_exec} -- {exec_command}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter pod name and command.")

    # 19
    pod_name_del = st.text_input("Pod Name to Delete", key="k8s_pod_del_name")
    if st.button("Delete Pod (kubectl delete pod)"):
        if pod_name_del:
            st.warning(f"This will delete pod '{pod_name_del}'. Confirm to proceed.")
            if st.checkbox(f"Confirm deletion of pod {pod_name_del}", key=f"confirm_del_pod_{pod_name_del}"):
                output, error = execute_kubectl_command_local(f"delete pod {pod_name_del}")
                if output: st.code(output)
                if error: st.error(error)
                if not error: st.success(f"Pod '{pod_name_del}' deleted.")
        else: st.warning("Please enter a pod name.")

    st.markdown("---")
    # Deployments
    # 20
    if st.button("Get Deployments (kubectl get deployments)"):
        output, error = execute_kubectl_command_local("get deployments -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 21
    deployment_name_create = st.text_input("Deployment Name to Create", key="k8s_dep_create_name")
    deployment_file = st.text_input("Deployment YAML File (e.g., my-app.yaml)", key="k8s_dep_create_file")
    if st.button("Create Deployment (kubectl create -f)"):
        if deployment_name_create and deployment_file:
            st.warning("Ensure the YAML file exists in your current working directory.")
            output, error = execute_kubectl_command_local(f"create -f {deployment_file}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Deployment '{deployment_name_create}' created from file '{deployment_file}'.")
        else: st.warning("Please enter a deployment name and YAML file path.")

    # 22
    deployment_name_desc = st.text_input("Deployment Name to Describe", key="k8s_dep_desc_name")
    if st.button("Describe Deployment (kubectl describe deployment)"):
        if deployment_name_desc:
            output, error = execute_kubectl_command_local(f"describe deployment {deployment_name_desc}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a deployment name.")
    
    # 23
    deployment_name_image = st.text_input("Deployment Name to Update Image", key="k8s_dep_image_name")
    container_name = st.text_input("Container Name", key="k8s_container_name")
    new_image = st.text_input("New Image (e.g., nginx:1.20)", key="k8s_new_image")
    if st.button("Update Deployment Image (kubectl set image)"):
        if deployment_name_image and container_name and new_image:
            output, error = execute_kubectl_command_local(f"set image deployment/{deployment_name_image} {container_name}={new_image}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Deployment '{deployment_name_image}' image updated to '{new_image}'.")
        else: st.warning("Please enter deployment name, container name, and new image.")

    # 24
    deployment_name_scale = st.text_input("Deployment Name to Scale", key="k8s_dep_scale_name")
    replicas = st.number_input("Number of Replicas", min_value=0, value=1, key="k8s_dep_replicas")
    if st.button("Scale Deployment (kubectl scale)"):
        if deployment_name_scale is not None and replicas is not None:
            output, error = execute_kubectl_command_local(f"scale deployment {deployment_name_scale} --replicas={replicas}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Deployment '{deployment_name_scale}' scaled to {replicas} replicas.")
        else: st.warning("Please enter a deployment name and number of replicas.")

    # 25
    deployment_name_autosca = st.text_input("Deployment Name to Autoscale", key="k8s_dep_autosca_name")
    min_replicas_hpa = st.number_input("Min Replicas", min_value=1, value=1, key="k8s_hpa_min_reps")
    max_replicas_hpa = st.number_input("Max Replicas", min_value=1, value=5, key="k8s_hpa_max_reps")
    cpu_percent_hpa = st.number_input("Target CPU Utilization (%)", min_value=1, value=80, key="k8s_hpa_cpu_percent")
    if st.button("Autoscale Deployment (kubectl autoscale)"):
        if deployment_name_autosca and min_replicas_hpa and max_replicas_hpa and cpu_percent_hpa:
            output, error = execute_kubectl_command_local(f"autoscale deployment {deployment_name_autosca} --min={min_replicas_hpa} --max={max_replicas_hpa} --cpu-percent={cpu_percent_hpa}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"HPA configured for deployment '{deployment_name_autosca}'.")
        else: st.warning("Please fill all autoscale fields.")

    # 26
    deployment_name_rollback = st.text_input("Deployment Name to Rollback", key="k8s_dep_rollback")
    if st.button("Rollback Deployment (kubectl rollout undo)"):
        if deployment_name_rollback:
            st.warning(f"This will rollback the deployment '{deployment_name_rollback}' to its previous revision.")
            output, error = execute_kubectl_command_local(f"rollout undo deployment/{deployment_name_rollback}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Deployment '{deployment_name_rollback}' rolled back.")
        else: st.warning("Please enter a deployment name.")

    # 27
    deployment_name_del = st.text_input("Deployment Name to Delete", key="k8s_dep_del_name")
    if st.button("Delete Deployment (kubectl delete deployment)"):
        if deployment_name_del:
            st.warning(f"This will delete deployment '{deployment_name_del}'. Confirm to proceed.")
            if st.checkbox(f"Confirm deletion of deployment {deployment_name_del}", key=f"confirm_del_dep_{deployment_name_del}"):
                output, error = execute_kubectl_command_local(f"delete deployment {deployment_name_del}")
                if output: st.code(output)
                if error: st.error(error)
                if not error: st.success(f"Deployment '{deployment_name_del}' deleted.")
        else: st.warning("Please enter a deployment name.")

    st.markdown("---")
    # StatefulSets
    # 28
    if st.button("Get StatefulSets (kubectl get statefulsets)"):
        output, error = execute_kubectl_command_local("get statefulsets -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 29
    ss_name = st.text_input("StatefulSet Name to Describe", key="k8s_ss_desc")
    if st.button("Describe StatefulSet"):
        if ss_name:
            output, error = execute_kubectl_command_local(f"describe statefulset {ss_name}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a StatefulSet name.")

    # DaemonSets
    # 30
    if st.button("Get DaemonSets (kubectl get daemonsets)"):
        output, error = execute_kubectl_command_local("get daemonsets -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 31
    ds_name = st.text_input("DaemonSet Name to Describe", key="k8s_ds_desc")
    if st.button("Describe DaemonSet"):
        if ds_name:
            output, error = execute_kubectl_command_local(f"describe daemonset {ds_name}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a DaemonSet name.")

    # 32
    if st.button("Get ReplicaSets"):
        output, error = execute_kubectl_command_local("get replicasets -o wide")
        if output: st.code(output)
        if error: st.error(error)

def display_k8s_networking_tasks_content():
    st.subheader("Networking Management Tasks")
    st.info("Manage Services, Ingresses, and Network Policies.")

    # Services
    # 33
    if st.button("Get Services (kubectl get services)"):
        output, error = execute_kubectl_command_local("get services -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 34
    svc_name_desc = st.text_input("Service Name to Describe", key="k8s_svc_desc_name")
    if st.button("Describe Service (kubectl describe service)"):
        if svc_name_desc:
            output, error = execute_kubectl_command_local(f"describe service {svc_name_desc}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a service name.")
    
    # 35
    deployment_to_expose = st.text_input("Deployment Name to Expose", key="k8s_expose_deployment")
    expose_type = st.selectbox("Service Type", ("ClusterIP", "NodePort", "LoadBalancer"), key="k8s_expose_type")
    expose_port = st.number_input("Service Port", min_value=1, value=80, key="k8s_expose_port")
    if st.button("Expose Deployment as a Service"):
        if deployment_to_expose and expose_type and expose_port:
            output, error = execute_kubectl_command_local(f"expose deployment {deployment_to_expose} --type={expose_type} --port={expose_port}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Deployment '{deployment_to_expose}' exposed as a {expose_type} service on port {expose_port}.")
        else: st.warning("Please fill all service exposure fields.")

    # 36
    svc_name_del = st.text_input("Service Name to Delete", key="k8s_svc_del_name")
    if st.button("Delete Service"):
        if svc_name_del:
            st.warning(f"This will delete service '{svc_name_del}'. Confirm to proceed.")
            if st.checkbox(f"Confirm deletion of service {svc_name_del}", key=f"confirm_del_svc_{svc_name_del}"):
                output, error = execute_kubectl_command_local(f"delete service {svc_name_del}")
                if output: st.code(output)
                if error: st.error(error)
                if not error: st.success(f"Service '{svc_name_del}' deleted.")
        else: st.warning("Please enter a service name.")

    # 37
    if st.button("Get Endpoints"):
        output, error = execute_kubectl_command_local("get endpoints -o wide")
        if output: st.code(output)
        if error: st.error(error)

    st.markdown("---")
    # Ingresses
    # 38
    if st.button("Get Ingresses (kubectl get ingress)"):
        output, error = execute_kubectl_command_local("get ingress -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 39
    ing_name_desc = st.text_input("Ingress Name to Describe", key="k8s_ing_desc_name")
    if st.button("Describe Ingress (kubectl describe ingress)"):
        if ing_name_desc:
            output, error = execute_kubectl_command_local(f"describe ingress {ing_name_desc}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter an ingress name.")

    # 40
    ing_name_del = st.text_input("Ingress Name to Delete", key="k8s_ing_del_name")
    if st.button("Delete Ingress"):
        if ing_name_del:
            st.warning(f"This will delete ingress '{ing_name_del}'. Confirm to proceed.")
            if st.checkbox(f"Confirm deletion of ingress {ing_name_del}", key=f"confirm_del_ing_{ing_name_del}"):
                output, error = execute_kubectl_command_local(f"delete ingress {ing_name_del}")
                if output: st.code(output)
                if error: st.error(error)
                if not error: st.success(f"Ingress '{ing_name_del}' deleted.")
        else: st.warning("Please enter an ingress name.")

    st.markdown("---")
    # NetworkPolicies
    # 41
    if st.button("Get NetworkPolicies (kubectl get networkpolicies)"):
        output, error = execute_kubectl_command_local("get networkpolicies -o wide")
        if output: st.code(output)
        if error: st.error(error)

def display_k8s_config_storage_tasks_content():
    st.subheader("Configuration & Storage Management Tasks")
    st.info("Manage ConfigMaps, Secrets, Persistent Volumes, and Persistent Volume Claims.")

    # ConfigMaps
    # 42
    if st.button("Get ConfigMaps (kubectl get configmaps)"):
        output, error = execute_kubectl_command_local("get configmaps -o wide")
        if output: st.code(output)
        if error: st.error(error)
    
    # 43
    cm_name_create = st.text_input("ConfigMap Name to Create", key="k8s_cm_create_name")
    cm_file = st.text_input("File Path for ConfigMap (e.g., config.txt)", key="k8s_cm_file")
    if st.button("Create ConfigMap (kubectl create configmap)"):
        if cm_name_create and cm_file:
            st.warning("Ensure the file exists in your current working directory.")
            output, error = execute_kubectl_command_local(f"create configmap {cm_name_create} --from-file={cm_file}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"ConfigMap '{cm_name_create}' created from file '{cm_file}'.")
        else: st.warning("Please enter a ConfigMap name and a file path.")

    # 44
    cm_name_desc = st.text_input("ConfigMap Name to Describe", key="k8s_cm_desc_name")
    if st.button("Describe ConfigMap"):
        if cm_name_desc:
            output, error = execute_kubectl_command_local(f"describe configmap {cm_name_desc}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a ConfigMap name.")

    # 45
    cm_name_del = st.text_input("ConfigMap Name to Delete", key="k8s_cm_del_name")
    if st.button("Delete ConfigMap"):
        if cm_name_del:
            st.warning(f"This will delete ConfigMap '{cm_name_del}'. Confirm to proceed.")
            if st.checkbox(f"Confirm deletion of ConfigMap {cm_name_del}", key=f"confirm_del_cm_{cm_name_del}"):
                output, error = execute_kubectl_command_local(f"delete configmap {cm_name_del}")
                if output: st.code(output)
                if error: st.error(error)
                if not error: st.success(f"ConfigMap '{cm_name_del}' deleted.")
        else: st.warning("Please enter a ConfigMap name.")

    st.markdown("---")
    # Secrets
    # 46
    if st.button("Get Secrets (kubectl get secrets)"):
        st.warning("Displaying secrets directly may expose sensitive information. Use caution.")
        output, error = execute_kubectl_command_local("get secrets")
        if output: st.code(output)
        if error: st.error(error)
    
    # 47
    secret_name_create = st.text_input("Secret Name to Create", key="k8s_secret_create_name")
    secret_key_val = st.text_input("Key=Value for Secret (e.g., username=admin)", key="k8s_secret_key_val")
    if st.button("Create Secret (kubectl create secret)"):
        if secret_name_create and secret_key_val:
            output, error = execute_kubectl_command_local(f"create secret generic {secret_name_create} --from-literal={secret_key_val}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Secret '{secret_name_create}' created.")
        else: st.warning("Please enter a secret name and a key-value pair.")

    # 48
    secret_name_desc = st.text_input("Secret Name to Describe (not decode)", key="k8s_secret_desc_name")
    if st.button("Describe Secret"):
        if secret_name_desc:
            st.warning("Describing secrets shows base64 encoded data. Decoding not performed for security.")
            output, error = execute_kubectl_command_local(f"describe secret {secret_name_desc}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a Secret name.")

    # 49
    secret_name_del = st.text_input("Secret Name to Delete", key="k8s_secret_del_name")
    if st.button("Delete Secret"):
        if secret_name_del:
            st.warning(f"This will delete Secret '{secret_name_del}'. Confirm to proceed.")
            if st.checkbox(f"Confirm deletion of Secret {secret_name_del}", key=f"confirm_del_secret_{secret_name_del}"):
                output, error = execute_kubectl_command_local(f"delete secret {secret_name_del}")
                if output: st.code(output)
                if error: st.error(error)
                if not error: st.success(f"Secret '{secret_name_del}' deleted.")
        else: st.warning("Please enter a Secret name.")

    st.markdown("---")
    # Persistent Volumes
    # 50
    if st.button("Get Persistent Volumes (kubectl get pv)"):
        output, error = execute_kubectl_command_local("get pv -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 51
    if st.button("Get Persistent Volume Claims (kubectl get pvc)"):
        output, error = execute_kubectl_command_local("get pvc -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 52
    pvc_name_desc = st.text_input("PVC Name to Describe", key="k8s_pvc_desc_name")
    if st.button("Describe PVC"):
        if pvc_name_desc:
            output, error = execute_kubectl_command_local(f"describe pvc {pvc_name_desc}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a PVC name.")

def display_k8s_advanced_tasks_content():
    st.subheader("Advanced Operations Tasks")
    st.info("Execute advanced operations including applying YAML and patching resources.")

    st.markdown("### Apply/Delete YAML Manifests")
    yaml_content = st.text_area("Kubernetes YAML Manifest Content", height=300, key="k8s_yaml_content")
    yaml_filename = st.text_input("Temporary YAML Filename (e.g., my-app.yaml)", "temp-k8s-manifest.yaml")

    # 53
    if st.button("Apply YAML (kubectl apply -f)"):
        if yaml_content and yaml_filename:
            temp_path = os.path.join(os.getcwd(), yaml_filename)

            try:
                with open(temp_path, "w") as f:
                    f.write(yaml_content)
                st.info(f"Temporary YAML file created at: {temp_path}")
            except Exception as e:
                st.error(f"Error writing YAML file locally: {e}")
                return

            apply_output, apply_error = execute_kubectl_command_local(f"apply -f {temp_path}")
            if apply_output: st.code(apply_output)
            if apply_error: st.error(apply_error)
            if not apply_error: st.success(f"Manifest '{yaml_filename}' applied.")

            # Clean up temporary file
            try:
                os.remove(temp_path)
                st.info(f"Cleaned up temporary YAML file: {temp_path}")
            except Exception as e:
                st.warning(f"Could not remove temporary YAML file: {e}")
        else: st.warning("Please provide YAML content and a filename.")

    # 54
    if st.button("Delete YAML (kubectl delete -f)"):
        if yaml_content and yaml_filename:
            temp_path = os.path.join(os.getcwd(), yaml_filename)

            try:
                with open(temp_path, "w") as f:
                    f.write(yaml_content)
                st.info(f"Temporary YAML file created at: {temp_path}")
            except Exception as e:
                st.error(f"Error writing YAML file locally: {e}")
                return

            st.warning(f"This will delete resources defined in '{yaml_filename}'. Confirm to proceed.")
            if st.checkbox(f"Confirm deletion of resources from {yaml_filename}", key=f"confirm_del_yaml_{yaml_filename}"):
                delete_output, delete_error = execute_kubectl_command_local(f"delete -f {temp_path}")
                if delete_output: st.code(delete_output)
                if delete_error: st.error(delete_error)
                if not delete_error: st.success(f"Resources from '{yaml_filename}' deleted.")

            try:
                os.remove(temp_path)
                st.info(f"Cleaned up temporary YAML file: {temp_path}")
            except Exception as e:
                st.warning(f"Could not remove temporary YAML file: {e}")
        else: st.warning("Please provide YAML content and a filename.")

    st.markdown("---")
    st.write("### Label & Taint Nodes")
    node_name_label = st.text_input("Node Name for Label/Taint", key="k8s_node_label_name")
    # 55
    label_string = st.text_input("Label (e.g., disktype=ssd)", key="k8s_node_label_str")
    if st.button("Add Label to Node"):
        if node_name_label and label_string:
            output, error = execute_kubectl_command_local(f"label node {node_name_label} {label_string}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Label '{label_string}' added to node '{node_name_label}'.")
        else: st.warning("Please enter node name and label string.")

    # 56
    taint_string = st.text_input("Taint (e.g., key=value:NoSchedule)", key="k8s_node_taint_str")
    if st.button("Add Taint to Node"):
        if node_name_label and taint_string:
            output, error = execute_kubectl_command_local(f"taint node {node_name_label} {taint_string}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Taint '{taint_string}' added to node '{node_name_label}'.")
        else: st.warning("Please enter node name and taint string.")

    # 57
    if st.button("Remove Taint from Node"):
        if node_name_label and taint_string:
            output, error = execute_kubectl_command_local(f"taint node {node_name_label} {taint_string}-")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Taint '{taint_string}' removed from node '{node_name_label}'.")
        else: st.warning("Please enter node name and taint string.")

def display_k8s_troubleshooting_tasks_content():
    st.subheader("Troubleshooting & Debugging Tasks")
    st.info("Tools to help diagnose issues in your cluster.")

    # 58
    pod_name_logs_troubleshoot = st.text_input("Pod Name for Logs", key="k8s_pod_logs_name_ts")
    if st.button("View Pod Logs (kubectl logs)"):
        if pod_name_logs_troubleshoot:
            output, error = execute_kubectl_command_local(f"logs {pod_name_logs_troubleshoot}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a pod name.")

    # 59
    pod_name_log_filter = st.text_input("Pod Name to Stream Logs", key="pod_name_log_filter")
    if st.button("Stream Pod Logs (kubectl logs -f)"):
        if pod_name_log_filter:
            st.info(f"Streaming logs for pod '{pod_name_log_filter}'. This will block until the app is re-run or the stream is broken.")
            output, error = execute_kubectl_command_local(f"logs -f {pod_name_log_filter}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a pod name to stream logs.")

    # 60
    exec_pod_name_ts = st.text_input("Pod name", key="exec_pod_name_ts")
    exec_command_ts = st.text_input("Command (e.g., ls -l)", key="exec_command_ts")
    if st.button("Execute a Command in a Container"):
        if exec_pod_name_ts and exec_command_ts:
            output, error = execute_kubectl_command_local(f"exec {exec_pod_name_ts} -- {exec_command_ts}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a pod name and command.")
    
    # 61
    if st.button("Get All Events (kubectl get events --sort-by='.lastTimestamp' | tail -n 20)"):
        output, error = execute_kubectl_command_local("get events --sort-by='.lastTimestamp' | tail -n 20")
        if output: st.code(output)
        if error: st.error(error)

    # 62
    node_name_debug = st.text_input("Node Name to Describe (for troubleshooting)", key="k8s_node_debug_name")
    if st.button("Describe Node (for troubleshooting)"):
        if node_name_debug:
            output, error = execute_kubectl_command_local(f"describe node {node_name_debug}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a node name.")

    # 63
    if st.button("Get All Resources in All Namespaces (kubectl get all -A)"):
        output, error = execute_kubectl_command_local("get all --all-namespaces")
        if output: st.code(output)
        if error: st.error(error)

    # 64
    if st.button("Get Top Nodes (kubectl top nodes)"):
        st.info("Requires Kubernetes Metrics Server to be installed in your cluster.")
        output, error = execute_kubectl_command_local("top nodes")
        if output: st.code(output)
        if error: st.error(error)

    # 65
    if st.button("Get Top Pods (kubectl top pods)"):
        st.info("Requires Kubernetes Metrics Server to be installed in your cluster.")
        output, error = execute_kubectl_command_local("top pods")
        if output: st.code(output)
        if error: st.error(error)

    # 66
    if st.button("Check `kube-system` Pod Status"):
        output, error = execute_kubectl_command_local("get pods -n kube-system -o wide")
        if output: st.code(output)
        if error: st.error(error)

    # 67
    if st.button("Get Failed Pods"):
        output, error = execute_kubectl_command_local("get pods --field-selector=status.phase=Failed")
        if output: st.code(output)
        if error: st.error(error)

    # 68
    debug_pod_name = st.text_input("Pod name to debug", key="debug_pod_name")
    if st.button("Debug Pod (kubectl debug)"):
        if debug_pod_name:
            st.warning("This creates an ephemeral debug container. Requires `kubectl debug` and a compatible K8s version.")
            output, error = execute_kubectl_command_local(f"debug {debug_pod_name} -it --image=busybox --target={debug_pod_name}")
            if output: st.code(output)
            if error: st.error(error)
            if not error: st.success(f"Debug container attached to pod '{debug_pod_name}'. You might need to open a separate terminal to interact.")
        else: st.warning("Please enter a pod name to debug.")
    
    # 69
    resource_name = st.text_input("Resource Name (e.g., my-pod)", key="troubleshoot_res_name")
    resource_type = st.text_input("Resource Type (e.g., pod)", key="troubleshoot_res_type")
    if st.button("Get Pods by Owner Reference"):
        if resource_name and resource_type:
            output, error = execute_kubectl_command_local(f"get pods --field-selector=metadata.ownerReferences[0].name={resource_name},metadata.ownerReferences[0].kind={resource_type}")
            if output: st.code(output)
            if error: st.error(error)
        else: st.warning("Please enter a resource name and type.")

# ---- Sidebar main menu ----
st.sidebar.title("🚀 SmartOps Dashboard")
main_page = st.sidebar.selectbox("Choose Section", [
    "HOME",
    "Python Tasks",
    "SSH Remote Executor", 
    "Secure File Manager",
    "Smart_Attendance_System",
    "AWS Tasks",
    "AI Business Planner",
    "Git Tasks",
    "Docker Tasks",
    "Kubernetes Tasks",
    "Linux Tasks",
    "Windows Tasks",
])

# ------------------ HOME SECTION ------------------
if main_page == "HOME":
    st.title("🏠 Welcome to SmartOps Dashboard")
    
    home_page = st.selectbox("Choose Page", ["Anant-project"])
    
    if home_page == "Anant-project":
        # Simple page with just the highlighted name using default Streamlit UI
        st.markdown("---")
        st.markdown(
            """
            <div style="text-align: center; padding: 50px;">
                <h1 style="color: #FF6B35; font-size: 3em; font-weight: bold;">
                    Anant
                </h1>
            </div>
            """, 
            unsafe_allow_html=True
        )
        st.markdown("---")

# ------------------ PYTHON TASKS ------------------
elif main_page == "Python Tasks":
    st.title("🐍 Python Tasks")
    task = st.selectbox("Choose Task", [
        "WhatsApp Automation (pywhatkit)",
        "Send Email (pywhatkit.send_mail)",
        "Twilio Call",
        "System RAM Info",
        "Random Art (OpenCV)",
        "Web Scraper -> PDF",
        "Send SMS (Twilio)"
    ])
    st.markdown("---")

    if task == "WhatsApp Automation (pywhatkit)":
        st.subheader("Send WhatsApp Message (Scheduled)")
        phone = st.text_input("Recipient Phone Number (e.g. +911234567890)", "+91")
        message = st.text_input("Message", "Hello from Streamlit!")
        hour = st.number_input("Hour (24h)", 0, 23, 12)
        minute = st.number_input("Minute", 0, 59, 0)
        if st.button("Schedule WhatsApp Message"):
            if not pywhatkit:
                st.error("pywhatkit not installed. Install via: pip install pywhatkit")
            else:
                try:
                    pywhatkit.sendwhatmsg(phone, message, int(hour), int(minute))
                    st.success("Message scheduled — a browser window will open at the scheduled time.")
                except Exception as e:
                    st.error(f"Error: {e}")

    elif task == "Send Email (pywhatkit.send_mail)":
        st.subheader("Send Email (pywhatkit)")
        sender = st.text_input("Sender Email (Gmail recommended)")
        password = st.text_input("App Password (Gmail app password)", type="password")
        receiver = st.text_input("Receiver Email")
        subject = st.text_input("Subject")
        body = st.text_area("Email Body")
        if st.button("Send Email"):
            if not pywhatkit:
                st.error("pywhatkit not installed.")
            else:
                try:
                    pywhatkit.send_mail(sender, password, subject, body, receiver)
                    st.success("Email sent successfully.")
                except Exception as e:
                    st.error(f"Failed: {e}")

    elif task == "Twilio Call":
        st.subheader("Place a Call via Twilio")
        sid = st.text_input("Twilio Account SID")
        token = st.text_input("Twilio Auth Token", type="password")
        from_num = st.text_input("From (Twilio number, e.g. +1xxx)")
        to_num = st.text_input("To (recipient number)")
        if st.button("Call"):
            if not TwilioClient:
                st.error("twilio package not installed. Install via: pip install twilio")
            else:
                try:
                    client = TwilioClient(sid, token)
                    call = client.calls.create(
                        url="http://demo.twilio.com/docs/classic.mp3",
                        from_=from_num,
                        to=to_num
                    )
                    st.success(f"Call initiated. SID: {call.sid}")
                except Exception as e:
                    st.error(f"Call failed: {e}")

    elif task == "System RAM Info":
        st.subheader("System Memory Information")
        if not psutil:
            st.error("psutil not installed. Install via: pip install psutil")
        else:
            mem = psutil.virtual_memory()
            st.metric("Total RAM (GB)", f"{mem.total / (1024**3):.2f}")
            st.metric("Available RAM (GB)", f"{mem.available / (1024**3):.2f}")
            st.metric("Used %", f"{mem.percent}%")

    elif task == "Random Art (OpenCV)":
        st.subheader("Random Circle Art (OpenCV)")
        if np is None or cv2 is None:
            st.error("numpy or opencv not installed. Install via: pip install numpy opencv-python")
        else:
            if st.button("Generate Art"):
                img = np.zeros((500, 500, 3), dtype=np.uint8)
                for _ in range(100):
                    center = np.random.randint(0, 500, 2)
                    radius = np.random.randint(5, 60)
                    color = np.random.randint(0, 255, 3).tolist()
                    cv2.circle(img, tuple(center), radius, color, -1)
                st.image(img[:, :, ::-1], caption="Random Circles", use_column_width=True)

    elif task == "Web Scraper -> PDF":
        st.subheader("Scrape a webpage and save as PDF")
        url = st.text_input("Website URL (include http:// or https://)")
        if st.button("Scrape and Generate PDF"):
            if not BeautifulSoup or not FPDF:
                st.error("bs4 or fpdf not installed. Install via: pip install beautifulsoup4 fpdf2")
            else:
                if not url:
                    st.warning("Please enter a URL.")
                else:
                    try:
                        r = requests.get(url, timeout=10)
                        soup = BeautifulSoup(r.content, "html.parser")
                        title = soup.title.string.strip() if soup.title else "No Title"
                        text = soup.get_text(separator="\n", strip=True)
                        
                        pdf = FPDF()
                        pdf.add_page()
                        pdf.set_font("Arial", size=12)
                        
                        safe_text = text.encode('latin-1', 'replace').decode('latin-1')[:8000]
                        pdf.multi_cell(0, 8, f"Website: {url}\n\nTitle: {title}\n\n--- Page Text ---\n{safe_text}")
                        path = "scraped_site.pdf"
                        pdf.output(path)
                        
                        with open(path, "rb") as f:
                            st.download_button("Download PDF", f.read(), file_name="scraped_site.pdf", mime="application/pdf")
                        st.success("PDF generated successfully.")
                    except Exception as e:
                        st.error(f"Failed: {e}")

    elif task == "Send SMS (Twilio)":
        st.subheader("Send SMS via Twilio")
        sms_sid = st.text_input("Twilio SID")
        sms_token = st.text_input("Twilio Token", type="password")
        from_sms = st.text_input("From (Twilio number)")
        to_sms = st.text_input("To (recipient)")
        sms_body = st.text_area("Message", "Hello from Streamlit!")
        if st.button("Send SMS"):
            if not TwilioClient:
                st.error("twilio package not installed.")
            else:
                try:
                    client = TwilioClient(sms_sid, sms_token)
                    msg = client.messages.create(body=sms_body, from_=from_sms, to=to_sms)
                    st.success(f"SMS sent successfully. SID: {msg.sid}")
                except Exception as e:
                    st.error(f"Failed: {e}")

# ------------------ SSH Remote Executor ------------------
elif main_page == "SSH Remote Executor":
    st.title("🔐 SSH Remote Executor")
    if paramiko is None:
        st.error("paramiko not installed. Install via: pip install paramiko")
    else:
        ssh_host = st.text_input("SSH Host (IP or hostname)")
        ssh_user = st.text_input("SSH Username")
        ssh_pass = st.text_input("SSH Password", type="password")
        ssh_cmd = st.text_area("Command(s) to run", "ls -la")
        if st.button("Run over SSH"):
            if not all([ssh_host, ssh_user, ssh_pass, ssh_cmd]):
                st.warning("Please fill in all fields.")
            else:
                try:
                    ssh = paramiko.SSHClient()
                    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                    ssh.connect(ssh_host, username=ssh_user, password=ssh_pass, timeout=10)
                    stdin, stdout, stderr = ssh.exec_command(ssh_cmd)
                    out = stdout.read().decode()
                    err = stderr.read().decode()
                    if out:
                        st.code(out, language="bash")
                    if err:
                        st.error(f"Error output:\n{err}")
                    ssh.close()
                    st.success("Command executed successfully.")
                except Exception as e:
                    st.error(f"SSH Error: {e}")

# ------------------ Secure File Manager ------------------
elif main_page == "Secure File Manager":
    st.title("📂 Secure File Manager")
    directory = st.text_input("Enter Directory Path", os.getcwd())
    
    if directory and os.path.exists(directory):
        try:
            files = sorted(os.listdir(directory))
            search = st.text_input("Search files/folders")
            filtered = [f for f in files if search.lower() in f.lower()] if search else files

            with st.expander("📁 Files & Folders", expanded=True):
                if not filtered:
                    st.info("No matching files found.")
                else:
                    for f in filtered:
                        full_path = os.path.join(directory, f)
                        try:
                            size_kb = os.path.getsize(full_path) / 1024 if os.path.isfile(full_path) else 0
                            file_type = "📁 Folder" if os.path.isdir(full_path) else f"📄 File ({Path(f).suffix or 'no ext'})"
                            st.write(f"{f} — {file_type} — {size_kb:.2f} KB")
                            
                            if os.path.isfile(full_path):
                                try:
                                    with open(full_path, "rb") as file:
                                        st.download_button(
                                            f"⬇ Download {f}", 
                                            data=file.read(), 
                                            file_name=f,
                                            key=f"download_{f}"
                                        )
                                except Exception as e:
                                    st.error(f"Cannot read {f}: {e}")
                        except Exception as e:
                            st.error(f"Error accessing {f}: {e}")

            # File Upload
            uploaded = st.file_uploader("📤 Upload File")
            if uploaded:
                save_path = os.path.join(directory, uploaded.name)
                try:
                    with open(save_path, "wb") as f:
                        f.write(uploaded.getbuffer())
                    st.success(f"Uploaded '{uploaded.name}' successfully.")
                    
                    if uploaded.type and uploaded.type.startswith("image/"):
                        st.image(save_path, caption=uploaded.name)
                except Exception as e:
                    st.error(f"Upload failed: {e}")

        except PermissionError:
            st.error("Permission denied. Cannot access this directory.")
        except Exception as e:
            st.error(f"Error accessing directory: {e}")

# ------------------ Smart Attendance System ------------------
elif main_page == "Smart_Attendance_System":
    st.title("🎓 Smart Attendance System")
    
    if not all([cv2, np, pd, face_recognition, Image]):
        st.error("Required packages not installed. Install via: pip install opencv-python face-recognition pillow pandas openpyxl")
        st.stop()

    if "attendance_system" not in st.session_state:
        st.session_state.attendance_system = AttendanceSystem()

    system = st.session_state.attendance_system
    attendance_page = st.selectbox("Choose Function", 
                                  ["📸 Mark Attendance", "👥 Manage Students", "📊 Dashboard"])

    if attendance_page == "📸 Mark Attendance":
        st.subheader("📸 Live Attendance Marking")
        
        camera_input = st.camera_input("Take a picture for attendance")
        
        if camera_input is not None:
            image = Image.open(camera_input)
            img_array = np.array(image)
            
            with st.spinner("🔍 Recognizing face..."):
                face_encodings = face_recognition.face_encodings(img_array)
                
            if face_encodings and system.known_face_encodings:
                matches = face_recognition.compare_faces(
                    system.known_face_encodings, face_encodings[0], tolerance=0.6)
                
                if any(matches):
                    match_idx = matches.index(True)
                    name = system.known_face_names[match_idx]
                    student_id = system.known_face_ids[match_idx]
                    
                    st.success(f"✅ Face recognized: {name} (ID: {student_id})")
                    
                    if st.button("✅ Mark Attendance", type="primary"):
                        # Use the improved mark_attendance method
                        success, message = system.mark_attendance(name, student_id, 0)
                        
                        if success:
                            st.success(message)
                            st.balloons()
                            # Force refresh of the page data
                            st.rerun()
                        else:
                            if "already marked" in message.lower():
                                st.warning(message)
                            else:
                                st.error(message)
                else:
                    st.error("❌ Face not recognized. Please enroll first.")
            else:
                st.error("❌ No face detected or no students enrolled")

    elif attendance_page == "👥 Manage Students":
        st.subheader("👥 Student Management")
        
        tab1, tab2 = st.tabs(["➕ Add Student", "📋 View Students"])
        
        with tab1:
            st.write("### Add New Student")
            
            col1, col2 = st.columns(2)
            with col1:
                student_name = st.text_input("Student Name")
                student_id = st.text_input("Student ID")
                
            with col2:
                uploaded_file = st.file_uploader("Upload Photo", type=['jpg', 'jpeg', 'png'])
                if uploaded_file:
                    image = Image.open(uploaded_file)
                    st.image(image, width=200)
                    
            if st.button("➕ Add Student"):
                if student_name and student_id and uploaded_file:
                    success, message = system.add_student(student_name, student_id, image)
                    if success:
                        st.success("Student enrolled successfully! 🎉")
                    else:
                        st.error(message)
                else:
                    st.warning("Please fill all fields")
        
        with tab2:
            st.write("### Enrolled Students")
            if system.known_face_names:
                students_df = pd.DataFrame({
                    "Name": system.known_face_names,
                    "Student ID": system.known_face_ids,
                    "Status": ["✅ Enrolled"] * len(system.known_face_names)
                })
                st.dataframe(students_df, use_container_width=True)
            else:
                st.info("No students enrolled yet")

    elif attendance_page == "📊 Dashboard":
        st.subheader("📊 Attendance Dashboard")
        
        # Add reset button in sidebar or as an expander
        with st.expander("🔧 Database Management"):
            st.warning("⚠️ Use these options carefully")
            if st.button("🔄 Reset Attendance Data", type="secondary"):
                success, message = system.reset_attendance_data()
                if success:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)
        
        df = system.get_attendance_data()
        
        if not df.empty:
            stats = system.get_attendance_stats(df)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", stats["total_records"])
            with col2:
                st.metric("Unique Students", stats["unique_students"])
            with col3:
                st.metric("Today's Attendance", stats["today_attendance"])
        
            st.write("### 📋 Attendance Records")
            st.dataframe(df, use_container_width=True)
        
            # Download options
            col1, col2 = st.columns(2)
            with col1:
                csv = df.to_csv(index=False)
                st.download_button("📥 Download CSV", csv, "attendance.csv", "text/csv")
            with col2:
                # Create a proper Excel file for download
                buffer = BytesIO()
                with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                    df.to_excel(writer, sheet_name='Attendance', index=False)
                buffer.seek(0)
                st.download_button(
                    "📥 Download Excel", 
                    buffer.getvalue(), 
                    "attendance.xlsx", 
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
        
        else:
            st.info("No attendance records yet")
            st.markdown("### 🚀 Get Started:")
            st.markdown("1. Go to **Manage Students** to add students")
            st.markdown("2. Go to **Mark Attendance** to start tracking")

# ------------------ AWS Tasks ------------------
elif main_page == "AWS Tasks":
    st.title("☁️ AWS Tasks & Management")
    
    if not boto3:
        st.error("boto3 not installed. Install via: pip install boto3 pymongo")
        st.stop()

    st.warning("⚠️ Ensure AWS credentials are configured")

    aws_task = st.selectbox("Choose AWS Task", [
        "📖 AWS Blogs & Case Studies",
        "🖥️ EC2 Management", 
        "📊 CloudWatch Logs",
        "💾 S3 Storage Classes",
        "🎤 Amazon Transcribe"
    ])

    if aws_task == "📖 AWS Blogs & Case Studies":
        st.subheader("AWS Case Studies & Guidance")
        
        st.write("### Case Study: Media & Podcast Platform")
        st.info("""
        **Problem:** Media producers storing raw podcasts but lacking searchable transcripts.
        
        **Solution:** Use S3 for storage, S3 PUT event triggers Lambda which starts Amazon Transcribe, 
        storing transcripts in S3 as JSON. Results indexed into OpenSearch for search.
        
        **Impact:** Faster content discovery, repurposing segments, lower archival cost.
        """)

    elif aws_task == "🖥️ EC2 Management":
        st.subheader("EC2 Instance Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("### Launch Instance")
            region = st.text_input("Region", "us-east-1")
            ami_id = st.text_input("AMI ID")
            instance_type = st.text_input("Instance Type", "t3.micro")
            
            if st.button("Launch Instance"):
                if ami_id:
                    try:
                        ec2 = boto3_client("ec2", region)
                        response = ec2.run_instances(ImageId=ami_id, InstanceType=instance_type, 
                                                   MinCount=1, MaxCount=1)
                        instance_id = response['Instances'][0]['InstanceId']
                        st.success(f"Instance launched: {instance_id}")
                    except Exception as e:
                        st.error(f"Error: {e}")
                else:
                    st.warning("Please provide AMI ID")
        
        with col2:
            st.write("### Manage Instance")
            instance_id = st.text_input("Instance ID")
            
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Start"):
                    try:
                        ec2 = boto3_client("ec2", region)
                        ec2.start_instances(InstanceIds=[instance_id])
                        st.success("Start requested")
                    except Exception as e:
                        st.error(f"Error: {e}")
                        
            with col_b:
                if st.button("Stop"):
                    try:
                        ec2 = boto3_client("ec2", region)
                        ec2.stop_instances(InstanceIds=[instance_id])
                        st.success("Stop requested")
                    except Exception as e:
                        st.error(f"Error: {e}")

    elif aws_task == "📊 CloudWatch Logs":
        st.subheader("CloudWatch Logs Viewer")
        
        cw_region = st.text_input("CloudWatch Region", "us-east-1")
        log_group = st.text_input("Log Group Name", "/aws/lambda/your-function")
        minutes = st.number_input("Minutes to look back", 1, 1440, 60)
        
        if st.button("Fetch Logs"):
            try:
                logs = boto3_client("logs", cw_region)
                streams = logs.describe_log_streams(logGroupName=log_group, 
                                                  orderBy='LastEventTime', descending=True, limit=5)
                
                events_out = []
                for stream in streams.get('logStreams', []):
                    start_time = int((datetime.datetime.utcnow() - datetime.timedelta(minutes=minutes)).timestamp() * 1000)
                    events = logs.get_log_events(logGroupName=log_group, 
                                               logStreamName=stream['logStreamName'],
                                               startTime=start_time, limit=100)
                    events_out.extend(events.get('events', []))
                
                if events_out:
                    for event in sorted(events_out, key=lambda x: x['timestamp'])[-50:]:
                        timestamp = datetime.datetime.utcfromtimestamp(event['timestamp']/1000.0).isoformat()
                        st.text(f"{timestamp} — {event['message']}")
                else:
                    st.info("No events found")
            except Exception as e:
                st.error(f"CloudWatch error: {e}")

    elif aws_task == "💾 S3 Storage Classes":
        st.subheader("S3 Storage Classes Demo")
        
        s3_region = st.text_input("S3 Region", "us-east-1")
        bucket_name = st.text_input("Bucket Name")
        object_key = st.text_input("Object Key", "demo/test.txt")
        content = st.text_area("Content to Upload", "Hello from Streamlit AWS demo")
        storage_class = st.selectbox("Storage Class", 
                                   ["STANDARD", "INTELLIGENT_TIERING", "STANDARD_IA", "GLACIER"])
        
        if st.button("Upload Object"):
            if bucket_name:
                try:
                    s3 = boto3_client("s3", s3_region)
                    s3.put_object(Bucket=bucket_name, Key=object_key, 
                                Body=content.encode('utf-8'), StorageClass=storage_class)
                    st.success(f"Uploaded {object_key} with storage class {storage_class}")
                except Exception as e:
                    st.error(f"S3 error: {e}")
            else:
                st.warning("Please provide bucket name")

    elif aws_task == "🎤 Amazon Transcribe":
        st.subheader("Amazon Transcribe Demo")
        
        trans_region = st.text_input("Transcribe Region", "us-east-1")
        audio_bucket = st.text_input("Audio S3 Bucket")
        audio_key = st.text_input("Audio S3 Key (e.g., audio/sample.mp3)")
        
        if st.button("Start Transcription Job"):
            if audio_bucket and audio_key:
                try:
                    transcribe = boto3_client("transcribe", trans_region)
                    job_name = f"job-{int(time.time())}"
                    media_uri = f"s3://{audio_bucket}/{audio_key}"
                    
                    transcribe.start_transcription_job(
                        TranscriptionJobName=job_name,
                        Media={'MediaFileUri': media_uri},
                        MediaFormat=audio_key.split('.')[-1],
                        LanguageCode="en-US"
                    )
                    st.success(f"Transcription job started: {job_name}")
                    st.info("Check AWS Console for job completion status")
                except Exception as e:
                    st.error(f"Transcribe error: {e}")
            else:
                st.warning("Please provide audio bucket and key")

# ------------------ AI Business Planner ------------------
elif main_page == "AI Business Planner":
    st.title("🚀 AI Business Planner")
    st.markdown("Comprehensive business planning with AI assistance")

    # Initialize planner
    if 'planner' not in st.session_state:
        st.session_state.planner = BusinessPlanner()

    planner = st.session_state.planner

    # Navigation
    with st.sidebar:
        st.title("🚀 Navigation")
        
        if not genai:
            st.error("⚠ Google Generative AI module not installed!")
            st.code("pip install google-generativeai", language="bash")
        elif not Config.GEMINI_API_KEY:
            st.warning("⚠ Gemini API Key Required")
            api_key = st.text_input("Enter Gemini API Key:", type="password")
            if api_key:
                Config.GEMINI_API_KEY = api_key
                st.session_state.planner.init_gemini()
                st.rerun()
        elif planner.model:
            st.success(f"✅ {planner.model_name} Ready")
        else:
            st.info("Using fallback algorithms")

        page = st.selectbox("Choose Section:",
                            ["💬 AI Chat", "🔍 Business Analyzer", "📊 Dashboard", "🎯 Categories"])

    if page == "💬 AI Chat":
        st.header("💬 AI Business Assistant")
        st.markdown("Get expert guidance on business planning and startup ideas")

        # Quick action buttons
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            if st.button("💡 Startup Ideas", use_container_width=True):
                st.session_state.quick_msg = "Show me trending startup ideas"
        with col2:
            if st.button("🤖 AI Opportunities", use_container_width=True):
                st.session_state.quick_msg = "AI & Machine Learning startup ideas"
        with col3:
            if st.button("🌱 Climate Tech", use_container_width=True):
                st.session_state.quick_msg = "Sustainability & Green Tech ideas"
        with col4:
            if st.button("💰 Funding Guide", use_container_width=True):
                st.session_state.quick_msg = "How to get funding for my startup?"

        # Chat interface
        if 'messages' not in st.session_state:
            st.session_state.messages = []

        # Handle quick message
        if hasattr(st.session_state, 'quick_msg'):
            prompt = st.session_state.quick_msg
            delattr(st.session_state, 'quick_msg')

            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.spinner("🤖 AI is thinking..."):
                response = planner.chat_with_ai(prompt)
            st.session_state.messages.append({"role": "assistant", "content": response})

        # Display messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("Ask about startup ideas, funding, market trends..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("🤖 AI is analyzing..."):
                    response = planner.chat_with_ai(prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})

    elif page == "🔍 Business Analyzer":
        st.header("🔍 Business Idea Analyzer")
        st.markdown("Get comprehensive analysis of your business idea")

        with st.form("analyzer_form"):
            col1, col2 = st.columns([2, 1])

            with col1:
                name = st.text_input("Business Name", placeholder="e.g., EcoClean AI Solutions")
                description = st.text_area("Business Description",
                                           placeholder="Describe your business idea, target market, and unique value proposition...",
                                           height=120)

            with col2:
                category = st.selectbox("Business Category", list(Config.CATEGORIES.keys()))
                
                # Show sample ideas for selected category
                sample_ideas = Config.CATEGORIES[category][:3]
                st.markdown("💡 Sample Ideas:")
                for idea in sample_ideas:
                    st.markdown(f"• {idea}")

            analyze_btn = st.form_submit_button("🔍 Analyze Business Idea", use_container_width=True)

            if analyze_btn and name and description:
                with st.spinner("🔍 Analyzing your business idea..."):
                    idea = planner.analyze_business_idea(name, description, category)
                    planner.save_business_idea(idea)

                    st.success("✅ Analysis completed!")

                    # Metrics row
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("AI Rating", f"{idea.rating:.1f}/10")
                    with col2:
                        if idea.rating >= 8:
                            st.success("🌟 Excellent!")
                        elif idea.rating >= 6:
                            st.warning("⚡ Good Potential!")
                        else:
                            st.info("🔄 Needs Work")
                    with col3:
                        st.metric("Category", category.split('&')[0])

                    # Full analysis
                    st.markdown("### 🔍 Business Analysis:")
                    st.markdown(idea.analysis)

            elif analyze_btn:
                st.error("Please fill in both business name and description!")

    elif page == "📊 Dashboard":
        st.header("📊 Business Analytics Dashboard")

        ideas_df = planner.get_business_ideas()

        if not ideas_df.empty:
            # Enhanced metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Ideas Analyzed", len(ideas_df))
            with col2:
                avg_rating = ideas_df['rating'].mean()
                st.metric("Average Rating", f"{avg_rating:.1f}/10")
            with col3:
                high_potential = len(ideas_df[ideas_df['rating'] >= 8])
                st.metric("High Potential", high_potential)
            with col4:
                st.metric("Categories Used", ideas_df['category'].nunique())

            # Recent activity
            st.subheader("📝 Recent Business Ideas")
            display_df = ideas_df[['name', 'category', 'rating', 'created_at']].head(10)
            display_df['rating'] = display_df['rating'].round(1)
            st.dataframe(display_df, use_container_width=True)

        else:
            st.info("🎯 No business ideas analyzed yet!")
            st.markdown("### 🚀 Get Started:")
            st.markdown("1. Go to *Business Analyzer* tab")
            st.markdown("2. Enter your business idea")
            st.markdown("3. Get instant AI analysis")

    elif page == "🎯 Categories":
        st.header("🎯 Business Categories Explorer")
        st.markdown("Explore business categories with startup ideas")

        # Search functionality
        search_term = st.text_input("🔍 Search categories:", placeholder="e.g., AI, healthcare, fintech...")

        # Filter categories based on search
        if search_term:
            filtered_categories = {k: v for k, v in Config.CATEGORIES.items()
                                   if search_term.lower() in k.lower() or
                                   any(search_term.lower() in idea.lower() for idea in v)}
        else:
            filtered_categories = Config.CATEGORIES

        # Display categories
        cols = st.columns(2)
        for i, (category, ideas) in enumerate(filtered_categories.items()):
            with cols[i % 2]:
                with st.expander(f"{category}"):
                    st.markdown("💡 Startup Ideas:")
                    for idea in ideas:
                        st.markdown(f"• {idea}")

# ------------------ Git Tasks ------------------
elif main_page == "Git Tasks":
    st.title("🔧 Git Tasks & Automation")
    st.markdown("Comprehensive Git operations and GitHub integration")

    git_task = st.selectbox("Choose Git Task", [
        "📤 Push to GitHub Repository",
        "🔄 Complete Git Workflow",
        "🍴 Fork, Clone & Pull Request"
    ])

    if git_task == "📤 Push to GitHub Repository":
        st.subheader("📤 Push File to Existing GitHub Repository")
        
        col1, col2 = st.columns(2)
        
        with col1:
            folder_path = st.text_input("Local Folder Path", "my_project")
            github_repo_name = st.text_input("GitHub Repository Name", "my-repo")
            username = st.text_input("GitHub Username")
            
        with col2:
            token = st.text_input("GitHub Personal Access Token", type="password")
            commit_message = st.text_input("Commit Message", "Added new file via Streamlit")
            
        uploaded_file = st.file_uploader("Choose file to upload", type=None)
        
        if st.button("📤 Push to GitHub"):
            if all([folder_path, github_repo_name, username, token, uploaded_file]):
                # Save uploaded file temporarily
                with open(uploaded_file.name, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                push_to_existing_github_repo(
                    folder_path, github_repo_name, token, username, 
                    uploaded_file.name, commit_message
                )
            else:
                st.warning("Please fill all fields and upload a file")

    elif git_task == "🔄 Complete Git Workflow":
        st.subheader("🔄 Complete Git Workflow (Clone → Branch → Commit → Merge)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            workflow_folder = st.text_input("Local Folder Path", "git_workflow")
            workflow_repo = st.text_input("Repository Name", "test-repo")
            
        with col2:
            workflow_user = st.text_input("GitHub Username")
            workflow_token = st.text_input("GitHub Token", type="password")
        
        if st.button("🔄 Run Git Workflow"):
            if all([workflow_folder, workflow_repo, workflow_user, workflow_token]):
                with st.spinner("Running Git workflow..."):
                    run_git_workflow(workflow_folder, workflow_repo, workflow_user, workflow_token)
            else:
                st.warning("Please fill all fields")

    elif git_task == "🍴 Fork, Clone & Pull Request":
        st.subheader("🍴 Fork Repository and Create Pull Request")
        
        col1, col2 = st.columns(2)
        
        with col1:
            original_repo = st.text_input("Original Repository (owner/repo)", "octocat/Hello-World")
            fork_folder = st.text_input("Local Folder Path", "forked_project")
            
        with col2:
            fork_user = st.text_input("Your GitHub Username")
            fork_token = st.text_input("Your GitHub Token", type="password")
        
        if st.button("🍴 Fork & Create PR"):
            if all([original_repo, fork_folder, fork_user, fork_token]):
                with st.spinner("Forking repository and creating PR..."):
                    try:
                        # Fork the repository
                        st.info("🔄 Forking the repository...")
                        fork_url = f"https://api.github.com/repos/{original_repo}/forks"
                        r = requests.post(fork_url, headers={
                            "Authorization": f"token {fork_token}",
                            "Accept": "application/vnd.github.v3+json"
                        })
                        
                        if r.status_code in (200, 202):
                            st.success("✅ Repository forked successfully!")
                            
                            # Extract repo name from original_repo
                            repo_name = original_repo.split('/')[-1]
                            
                            # Run the fork workflow
                            st.info("📝 You can now manually clone your fork and create a PR")
                            st.code(f"""
                            git clone https://github.com/{fork_user}/{repo_name}.git
                            cd {repo_name}
                            git checkout -b feature-branch
                            # Make your changes
                            git add .
                            git commit -m "Your contribution"
                            git push origin feature-branch
                            # Then create PR via GitHub web interface
                            """)
                        else:
                            st.error(f"❌ Fork failed: {r.status_code} {r.text}")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
            else:
                st.warning("Please fill all fields")

# ------------------ Docker Tasks ------------------
elif main_page == "Docker Tasks":
    st.title("🐳 Docker Management Dashboard")
    st.markdown("Comprehensive Docker container and image management")

    docker_page = st.selectbox("Choose Docker Function", [
        "🏠 Overview",
        "📦 Container Management",
        "🖼️ Image Management", 
        "🔧 Quick Commands",
        "📄 Dockerfile Generator"
    ])

    if docker_page == "🏠 Overview":
        st.header("🏠 Docker System Overview")
        
        # Quick stats
        col1, col2, col3 = st.columns(3)
        
        with col1:
            containers = get_containers()
            running_containers = len([c for c in containers if 'running' in c.get('State', '').lower()])
            st.metric("Running Containers", running_containers, len(containers) - running_containers)
        
        with col2:
            images = get_images()
            st.metric("Total Images", len(images))
        
        with col3:
            st.metric("Docker Status", "🟢 Active" if containers or images else "🔴 Inactive")

        # System info
        if st.button("📊 Show Docker System Info"):
            success, output = run_docker_command("docker info")
            if success:
                st.text(output)
            else:
                st.error(f"❌ Error: {output}")

    elif docker_page == "📦 Container Management":
        st.header("📦 Container Management")
        
        # Container operations
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🚀 Create & Run Container")
            image_name = st.text_input("Image Name:", placeholder="nginx:latest")
            container_name = st.text_input("Container Name (optional):", placeholder="my-nginx")
            port_mapping = st.text_input("Port Mapping (optional):", placeholder="80:80")
            
            if st.button("🐳 Run Container"):
                if image_name:
                    command = f"docker run -d"
                    if container_name:
                        command += f" --name {container_name}"
                    if port_mapping:
                        command += f" -p {port_mapping}"
                    command += f" {image_name}"
                    
                    success, output = run_docker_command(command)
                    if success:
                        st.success("✅ Container started successfully!")
                    else:
                        st.error(f"❌ Error: {output}")
                else:
                    st.warning("⚠️ Please enter an image name")
                
        with col2:
            st.markdown("### 🛑 Container Control")
            containers = get_containers()
            if containers:
                container_names = [c.get('Names', 'Unknown') for c in containers]
                selected_container = st.selectbox("Select Container:", container_names)
                
                col_a, col_b, col_c = st.columns(3)
                
                with col_a:
                    if st.button("▶️ Start"):
                        success, output = run_docker_command(f"docker start {selected_container}")
                        if success:
                            st.success("✅ Container started!")
                        else:
                            st.error(f"❌ Error: {output}")
                
                with col_b:
                    if st.button("⏹️ Stop"):
                        success, output = run_docker_command(f"docker stop {selected_container}")
                        if success:
                            st.success("✅ Container stopped!")
                        else:
                            st.error(f"❌ Error: {output}")
                
                with col_c:
                    if st.button("🗑️ Remove"):
                        success, output = run_docker_command(f"docker rm {selected_container}")
                        if success:
                            st.success("✅ Container removed!")
                        else:
                            st.error(f"❌ Error: {output}")
            else:
                st.info("No containers found")
        
        # Container list
        st.subheader("📋 Container List")
        containers = get_containers()
        if containers:
            df = pd.DataFrame(containers)
            st.dataframe(df[['Names', 'Image', 'Status', 'Ports']] if 'Names' in df.columns else df)
        else:
            st.info("No containers found")

    elif docker_page == "🖼️ Image Management":
        st.header("🖼️ Image Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("⬇️ Pull Image")
            pull_image = st.text_input("Image to Pull:", placeholder="nginx:latest")
            
            if st.button("⬇️ Pull Image"):
                if pull_image:
                    success, output = run_docker_command(f"docker pull {pull_image}")
                    if success:
                        st.success("✅ Image pulled successfully!")
                    else:
                        st.error(f"❌ Error: {output}")
                else:
                    st.warning("⚠️ Please enter an image name")
        
        with col2:
            st.subheader("🗑️ Remove Image")
            images = get_images()
            if images:
                image_names = [f"{img.get('Repository', 'Unknown')}:{img.get('Tag', 'latest')}" for img in images]
                selected_image = st.selectbox("Select Image:", image_names)
                force_remove = st.checkbox("Force remove")
                
                if st.button("🗑️ Remove Image"):
                    command = "docker rmi"
                    if force_remove:
                        command += " -f"
                    command += f" {selected_image}"
                    
                    success, output = run_docker_command(command)
                    if success:
                        st.success("✅ Image removed!")
                    else:
                        st.error(f"❌ Error: {output}")
            else:
                st.info("No images found")
        
        # Image list
        st.subheader("📋 Image List")
        images = get_images()
        if images:
            df = pd.DataFrame(images)
            st.dataframe(df)
        else:
            st.info("No images found")

    elif docker_page == "🔧 Quick Commands":
        st.header("🔧 Quick Docker Commands")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🧹 Cleanup Commands")
            
            if st.button("🧹 Remove Stopped Containers"):
                success, output = run_docker_command("docker container prune -f")
                if success:
                    st.success("✅ Stopped containers removed!")
                    st.text(output)
                else:
                    st.error(f"❌ Error: {output}")
            
            if st.button("🧹 Remove Unused Images"):
                success, output = run_docker_command("docker image prune -f")
                if success:
                    st.success("✅ Unused images removed!")
                    st.text(output)
                else:
                    st.error(f"❌ Error: {output}")
            
            if st.button("🧹 System Cleanup"):
                success, output = run_docker_command("docker system prune -f")
                if success:
                    st.success("✅ System cleanup completed!")
                    st.text(output)
                else:
                    st.error(f"❌ Error: {output}")
        
        with col2:
            st.subheader("📊 Information Commands")
            
            if st.button("📊 Show Docker Version"):
                success, output = run_docker_command("docker --version")
                if success:
                    st.text(output)
                else:
                    st.error(f"❌ Error: {output}")
            
            if st.button("📊 Show Disk Usage"):
                success, output = run_docker_command("docker system df")
                if success:
                    st.text(output)
                else:
                    st.error(f"❌ Error: {output}")
            
            if st.button("📊 Show Running Processes"):
                success, output = run_docker_command("docker ps")
                if success:
                    st.text(output)
                else:
                    st.error(f"❌ Error: {output}")

    elif docker_page == "📄 Dockerfile Generator":
        st.header("📄 Dockerfile Generator")
        st.markdown("Generate Dockerfiles for different application types")
        
        app_type = st.selectbox("Application Type", [
            "Python Flask App",
            "Node.js App", 
            "Static Website",
            "Custom"
        ])
        
        if app_type == "Python Flask App":
            dockerfile_content = """# Use the official Python runtime as a parent image
FROM python:3.9-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# Set work directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . /app/

# Expose port
EXPOSE 5000

# Run the application
CMD ["python", "app.py"]"""

        elif app_type == "Node.js App":
            dockerfile_content = """# Use the official Node.js runtime as a parent image
FROM node:16-alpine

# Set work directory
WORKDIR /app

# Copy package.json and package-lock.json
COPY package*.json ./

# Install dependencies
RUN npm ci --only=production

# Copy project files
COPY . .

# Expose port
EXPOSE 3000

# Run the application
CMD ["npm", "start"]"""

        elif app_type == "Static Website":
            dockerfile_content = """# Use nginx to serve static files
FROM nginx:alpine

# Copy static files to nginx directory
COPY . /usr/share/nginx/html

# Expose port
EXPOSE 80

# Start nginx
CMD ["nginx", "-g", "daemon off;"]"""

        else:  # Custom
            dockerfile_content = st.text_area("Custom Dockerfile Content:", 
                                            value="FROM ubuntu:20.04\n\n# Add your instructions here", 
                                            height=300)
        
        st.code(dockerfile_content, language='dockerfile')
        
        st.download_button(
            label="💾 Download Dockerfile",
            data=dockerfile_content,
            file_name="Dockerfile",
            mime="text/plain"
        )

# ------------------ Kubernetes Tasks ------------------
elif main_page == "Kubernetes Tasks":
    st.title("☸️ Kubernetes Management Dashboard")
    st.markdown("Comprehensive Kubernetes cluster management with kubectl commands")

    # Initialize session state for Kubernetes navigation
    if 'kubectl_local_ready' not in st.session_state:
        st.session_state.kubectl_local_ready = False
    if 'selected_k8s_sub_category' not in st.session_state:
        st.session_state.selected_k8s_sub_category = None

    # Verify kubectl setup
    st.write("These tasks will execute `kubectl` commands directly on this local machine. Ensure `kubectl` is installed and configured in your system's PATH, and has access to your Kubernetes cluster.")

    if st.button("Verify Local kubectl Setup"):
        output, error = execute_kubectl_command_local("version --client")
        if not error and "Client Version" in output:
            st.session_state.kubectl_local_ready = True
            st.success(f"Local kubectl client detected and ready! {output.splitlines()[0]}")
        else:
            st.session_state.kubectl_local_ready = False
            st.error(f"kubectl not ready: {error}. Please ensure kubectl is installed and in your PATH.")

    st.markdown("---")

    # Show Kubernetes sub-categories
    if st.session_state.kubectl_local_ready:
        k8s_page = st.selectbox("Choose Kubernetes Function", [
            "Cluster Overview",
            "Workloads Management",
            "Networking Management", 
            "Config & Storage Management",
            "Advanced Operations",
            "Troubleshooting & Debugging"
        ])

        if k8s_page == "Cluster Overview":
            display_k8s_cluster_overview_tasks_content()
        elif k8s_page == "Workloads Management":
            display_k8s_workloads_tasks_content()
        elif k8s_page == "Networking Management":
            display_k8s_networking_tasks_content()
        elif k8s_page == "Config & Storage Management":
            display_k8s_config_storage_tasks_content()
        elif k8s_page == "Advanced Operations":
            display_k8s_advanced_tasks_content()
        elif k8s_page == "Troubleshooting & Debugging":
            display_k8s_troubleshooting_tasks_content()
    else:
        st.warning("Please verify kubectl setup first before accessing Kubernetes functions.")

# ------------------ Linux Tasks ------------------
elif main_page == "Linux Tasks":
    st.title("🐧 Linux Tasks")
    st.markdown("Collection of Linux tutorials and guides:")

    def linkedin_button(url, text):
        st.markdown(f"""
        <a href="{url}" target="_blank" style="text-decoration: none;">
            <div style="
                background-color: #0A66C2;
                color: white;
                padding: 10px 20px;
                border-radius: 8px;
                margin: 10px 0;
                display: inline-block;
                font-weight: bold;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                transition: background-color 0.3s;
            ">
                🔗 {text}
            </div>
        </a>
        """, unsafe_allow_html=True)

    tasks = [
        {
            "title": "1. Companies Using Linux",
            "url": "https://www.linkedin.com/posts/anant-goyal-2799b1316_linux-opensource-learning-activity-7360672465632612352-5nEA?utm_source=share&utm_medium=member_desktop&rcm=ACoAAFpjYTIBhVBmPAbbokXm9iZXzWOfBPw1gU4",
            "description": "Learn about major companies that rely on Linux for their operations."
        },
        {
            "title": "2. Linux GUI Programs & Underlying Commands",
            "url": "https://www.linkedin.com/posts/anant-goyal-2799b1316_linux-opensource-learning-activity-7360673315042045952-LOCk?utm_source=share&utm_medium=member_desktop&rcm=ACoAAFpjYTIBhVBmPAbbokXm9iZXzWOfBPw1gU4",
            "description": "Discover the command-line equivalents of popular GUI applications."
        },
        {
            "title": "3. Difference between Ctrl+c and Ctrl+z",
            "url": "https://www.linkedin.com/posts/anant-goyal-2799b1316_linux-learning-processmanagement-activity-7360672514387169280-L4un?utm_source=share&utm_medium=member_desktop&rcm=ACoAAFpjYTIBhVBmPAbbokXm9iZXzWOfBPw1gU4",
            "description": "Command working behind the Ctrl+C and Ctrl+Z interrupt signals"
        },
        {
            "title": "4. Terminal Messaging Automation",
            "url": "https://www.linkedin.com/posts/anant-goyal-2799b1316_linux-bashscripting-automation-activity-7360674063826014210-UVAm?utm_source=share&utm_medium=member_desktop&rcm=ACoAAFpjYTIBhVBmPAbbokXm9iZXzWOfBPw1gU4",
            "description": "Send emails, WhatsApp messages, tweets, and SMS from the terminal."
        },
        {
            "title": "5. Additional Terminals and GUI Interfaces",
            "url": "https://www.linkedin.com/posts/anant-goyal-2799b1316_linux-opensource-productivity-activity-7360673669464932352-9wn_?utm_source=share&utm_medium=member_desktop&rcm=ACoAAFpjYTIBhVBmPAbbokXm9iZXzWOfBPw1gU4",
            "description": "Explore different terminal emulators and file managers for Linux."
        }
    ]

    for task in tasks:
        with st.expander(task["title"]):
            st.write(task["description"])
            linkedin_button(task["url"], "View Post on LinkedIn")

# ------------------ Windows Tasks ------------------
elif main_page == "Windows Tasks":
    st.title("🪟 Windows Automation Tasks")
    st.warning("⚠️ These tasks will execute system commands. Use with caution!")

    windows_task = st.selectbox("Choose a Windows Task:", [
        "Open Notepad", "Open Calculator", "Open Command Prompt", "Open File Explorer",
        "Open Chrome", "Open MS Word", "Open MS Excel", "Open Specific Folder",
        "Play Music Folder", "System Information", "Lock Screen"
    ])

    if windows_task == "Open Notepad":
        if st.button("🗒️ Open Notepad"):
            try:
                os.system("notepad")
                st.success("Notepad opened successfully!")
            except Exception as e:
                st.error(f"Failed to open Notepad: {e}")

    elif windows_task == "Open Calculator":
        if st.button("🧮 Open Calculator"):
            try:
                os.system("calc")
                st.success("Calculator opened successfully!")
            except Exception as e:
                st.error(f"Failed to open Calculator: {e}")

    elif windows_task == "Open Command Prompt":
        if st.button("💻 Open Command Prompt"):
            try:
                os.system("start cmd")
                st.success("Command Prompt opened successfully!")
            except Exception as e:
                st.error(f"Failed to open Command Prompt: {e}")

    elif windows_task == "Open File Explorer":
        if st.button("📁 Open File Explorer"):
            try:
                os.system("explorer")
                st.success("File Explorer opened successfully!")
            except Exception as e:
                st.error(f"Failed to open File Explorer: {e}")

    elif windows_task == "Open Chrome":
        if st.button("🌐 Open Chrome Browser"):
            try:
                os.system("start chrome")
                st.success("Chrome browser opened successfully!")
            except Exception as e:
                st.error(f"Failed to open Chrome: {e}")

    elif windows_task == "Open MS Word":
        if st.button("📝 Open Microsoft Word"):
            try:
                os.system("start winword")
                st.success("Microsoft Word opened successfully!")
            except Exception as e:
                st.error(f"Failed to open MS Word: {e}")

    elif windows_task == "Open MS Excel":
        if st.button("📊 Open Microsoft Excel"):
            try:
                os.system("start excel")
                st.success("Microsoft Excel opened successfully!")
            except Exception as e:
                st.error(f"Failed to open MS Excel: {e}")

    elif windows_task == "Open Specific Folder":
        folder_path = st.text_input("Enter full folder path:", placeholder="C:\\Users\\YourName\\Documents")
        if st.button("📂 Open Folder"):
            if folder_path:
                if os.path.exists(folder_path):
                    try:
                        os.startfile(folder_path)
                        st.success(f"Folder '{folder_path}' opened successfully!")
                    except Exception as e:
                        st.error(f"Failed to open folder: {e}")
                else:
                    st.error("❌ Path not found. Please check the folder path.")
            else:
                st.warning("Please enter a folder path.")

    elif windows_task == "Play Music Folder":
        music_dir = st.text_input("Music folder path:", value="C:\\Users\\Public\\Music")
        if st.button("🎵 Open Music Folder"):
            try:
                if os.path.exists(music_dir):
                    os.startfile(music_dir)
                    st.success("🎵 Music folder opened successfully!")
                else:
                    st.error("❌ Music folder not found. Please check the path.")
            except Exception as e:
                st.error(f"❌ Unable to open music folder: {e}")

    elif windows_task == "System Information":
        if st.button("ℹ️ Show System Information"):
            try:
                import platform
                st.write("**System Information:**")
                st.write(f"- **OS**: {platform.system()} {platform.release()}")
                st.write(f"- **Version**: {platform.version()}")
                st.write(f"- **Architecture**: {platform.architecture()[0]}")
                st.write(f"- **Processor**: {platform.processor()}")
                st.write(f"- **Machine**: {platform.machine()}")
                st.write(f"- **Node**: {platform.node()}")
                
                if psutil:
                    st.write(f"- **CPU Cores**: {psutil.cpu_count()}")
                    st.write(f"- **RAM**: {psutil.virtual_memory().total / (1024**3):.2f} GB")
                    st.write(f"- **Disk Usage**: {psutil.disk_usage('/').total / (1024**3):.2f} GB")
                
            except Exception as e:
                st.error(f"Failed to get system information: {e}")

    elif windows_task == "Lock Screen":
        st.warning("⚠️ This will lock your computer screen!")
        if st.button("🔒 Lock Screen", type="secondary"):
            try:
                os.system("rundll32.exe user32.dll,LockWorkStation")
                st.info("System locked.")
            except Exception as e:
                st.error(f"Failed to lock screen: {e}")

# Footer
st.markdown("---")
st.markdown("### 🚀 SmartOps Dashboard")
st.markdown("**Built with Streamlit** | A comprehensive automation and utility platform")
st.markdown("💡 **Tip**: Install required packages using pip for full functionality")

# Display current time
st.sidebar.markdown(f"**Current Time**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
