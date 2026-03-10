from flask import Flask, request, Response, redirect, render_template,session, url_for
# from help import run_file_task
from live_detect import run_task
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='face_recognition_models')
import face_recognition
import cv2
import sqlite3, os
from werkzeug.utils import secure_filename



app = Flask(__name__)
app.secret_key = "userapp"
UPLOAD_FOLDER = 'files'

# --- Database setup ---
def init_db():
    conn = sqlite3.connect('user_data.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    age INTEGER,
                    address TEXT,
                    aadhaar TEXT,
                    image_path TEXT
                )''')
    conn.commit()
    conn.close()
init_db()

@app.route("/", methods=["GET","POST"])
def home():
   if request.method == "POST":
        return redirect(url_for("upload"))
   
   return render_template("home.html")

@app.route('/upload', methods=["GET","POST"])
def upload():

    return render_template("upload_detail.html")

@app.route('/submit', methods=['POST'])
def submit():
    name = request.form['username']
    age = request.form['age']
    address = request.form['address']
    aadhaar = request.form['aadhaar']
    image = request.files['user_image']

    if image and image.filename != '':
        filename = secure_filename(image.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        image.save(filepath)

        # Save to SQLite
        conn = sqlite3.connect('user_data.db')
        c = conn.cursor()
        c.execute("INSERT INTO users (name, age, address, aadhaar, image_path) VALUES (?, ?, ?, ?, ?)",
                  (name, age, address, aadhaar, filepath))
        conn.commit()
        conn.close()

        return f''' <h1>All deatil are upload sucessfully !</h1><br><br>
           <a href="{url_for('logout')}"> Back To Home</a>'''

    else:
        return "No image uploaded", 400






@app.route("/logout")
def logout():

    return redirect(url_for("home"))



# @app.route('/search-data', methods=['POST'])
# def search_data():
#      return render_template('search_data.html')


@app.route('/run-live-script', methods=['POST'])
def run_live_script():
    result = run_task()
    print("DEBUG RESULT:", result)

    return render_template("test.html", result=result)




@app.route('/run-script', methods=['POST'])
def run_script():
    if 'image' not in request.files:
        return "❌ No image file found in request", 400

    image = request.files['image']

    if image.filename == "":
        return "❌ No selected file", 400

    # Save uploaded image
    current_dir = os.getcwd()
    folder_path = os.path.join(current_dir, "files")
    os.makedirs(folder_path, exist_ok=True)
    save_path = os.path.join(folder_path, "input-img.jpg")
    image.save(save_path)

    image_save = face_recognition.load_image_file(save_path)

    encodings = face_recognition.face_encodings(image_save)
    if len(encodings) == 0:
        return "❌ No face detected in the uploaded image", 400

    Encoding = encodings[0]

    result = run_task(Encoding)
    print("DEBUG RESULT:", result)

    return render_template("test.html", result=result)

