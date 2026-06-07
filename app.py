# app.py
# This is the main Flask application file that serves as our backend.
# It handles web page routing, parses user input, executes validations,
# maps location fallbacks, and executes multiple machine learning model predictions.
# In Phase 5 Stage 2, it integrates user dashboard, user-specific history, compare views, and route protection.

import os
import pickle
import difflib
import sqlite3
import csv
import io
from datetime import datetime
import pandas as pd
from flask import Flask, render_template, request, jsonify, make_response, session, flash, redirect, url_for
from functools import wraps

# Import secure hashing libraries
from werkzeug.security import generate_password_hash, check_password_hash

# Import ReportLab modules for PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

app = Flask(__name__)
# Secret key required for Flask session cookie signature and flash messages
app.secret_key = os.environ.get('SECRET_KEY', 'final-year-cse-project-key-2026')

# Constants for project paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CURRENT_DIR, 'model.pkl')
DATASET_PATH = os.path.join(CURRENT_DIR, 'dataset.csv')

# Global variables to store loaded ML models and location database
ml_model_lr = None
ml_model_dt = None
ml_model_rf = None
ml_model_metrics = None
ml_model_best = None
known_areas = []
area_sub_areas = {}

# ==========================================
# STEP 1: ROUTE PROTECTION DECORATOR
# ==========================================
def login_required(f):
    """
    Decorator to protect routes from guest access, redirecting unauthorized users to /login.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash("Please log in to access this page.", "error")
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ==========================================
# STEP 2: INITIALIZE DATABASE WITH MIGRATIONS
# ==========================================
def init_db():
    """
    Initializes the SQLite database. Creates predictions, users, and password_resets tables.
    Runs check-migrations to alter predictions table for compatibility.
    """
    db_path = os.path.join(CURRENT_DIR, 'predictions.db')
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 1. Create predictions table if not exists
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                location TEXT NOT NULL,
                area REAL NOT NULL,
                bhk INTEGER NOT NULL,
                bath INTEGER NOT NULL,
                price_lr REAL NOT NULL,
                price_dt REAL NOT NULL,
                price_rf REAL NOT NULL,
                predicted_price REAL NOT NULL,
                model_used TEXT NOT NULL
            )
        ''')
        
        # 2. Create users table if not exists
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at DATETIME NOT NULL
            )
        ''')
        
        # 3. Create password_resets table if not exists
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS password_resets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL,
                token TEXT NOT NULL UNIQUE,
                expires_at DATETIME NOT NULL
            )
        ''')
        
        # Create search_logs table if not exists
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS search_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                user_id INTEGER,
                main_area TEXT,
                sub_area TEXT,
                property_type TEXT,
                bhk INTEGER,
                bath INTEGER,
                min_price REAL,
                max_price REAL
            )
        ''')
        
        # 4. Backward Compatibility Check: Add new columns if missing from predictions
        cursor.execute("PRAGMA table_info(predictions)")
        columns = [row[1] for row in cursor.fetchall()]
        if 'user_id' not in columns:
            cursor.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")
            print("[DB Migration] Added 'user_id' column to predictions table.")
        if 'city' not in columns:
            cursor.execute("ALTER TABLE predictions ADD COLUMN city TEXT")
            print("[DB Migration] Added 'city' column to predictions table.")
        if 'property_type' not in columns:
            cursor.execute("ALTER TABLE predictions ADD COLUMN property_type TEXT")
            print("[DB Migration] Added 'property_type' column to predictions table.")
        if 'main_area' not in columns:
            cursor.execute("ALTER TABLE predictions ADD COLUMN main_area TEXT")
            print("[DB Migration] Added 'main_area' column to predictions table.")
        if 'sub_area' not in columns:
            cursor.execute("ALTER TABLE predictions ADD COLUMN sub_area TEXT")
            print("[DB Migration] Added 'sub_area' column to predictions table.")
            
        # Migrate NULL values for backward compatibility
        cursor.execute("UPDATE predictions SET main_area = location WHERE main_area IS NULL")
        cursor.execute("UPDATE predictions SET sub_area = 'Average' WHERE sub_area IS NULL")
            
        conn.commit()
        conn.close()
        print("[+] SQLite database initialized successfully with migrations.")
    except Exception as e:
        print(f"[x] Error initializing database: {e}")

# ==========================================
# STEP 3: INITIALIZE AND LOAD ML MODELS
# ==========================================
def load_saved_model():
    """
    Loads the trained model.pkl dictionary. If the file is missing,
    it automatically triggers model training first so the application never crashes!
    Also pre-caches unique areas and sub-areas mapping from dataset.csv.
    """
    global ml_model_lr, ml_model_dt, ml_model_rf, ml_model_metrics, ml_model_best, known_areas, area_sub_areas
    
    # 1. Initialize SQLite Database
    init_db()
    
    # 2. If model file doesn't exist, train it first
    if not os.path.exists(MODEL_PATH):
        print("[!] Warning: model.pkl not found! Automatically training the model first...")
        try:
            from model import train_model
            train_model()
        except Exception as e:
            print(f"[x] Error during auto-training: {e}")
            return False
            
    # 3. Load the trained models and metrics dictionary using pickle
    print(f"[*] Loading machine learning model dictionary from: {MODEL_PATH}")
    try:
        with open(MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
            
        # Parse pipelines and evaluation details
        ml_model_lr = model_data['lr']
        ml_model_dt = model_data['dt']
        ml_model_rf = model_data['rf']
        ml_model_metrics = model_data['metrics']
        ml_model_best = model_data['best_model']
        
        print(f"[+] Loaded models successfully. Best model: {ml_model_best.upper()}")
    except Exception as e:
        print(f"[x] Error loading model.pkl: {e}")
        return False

    # 4. Load known areas and sub-areas from dataset.csv for validation & matching
    if os.path.exists(DATASET_PATH):
        try:
            df = pd.read_csv(DATASET_PATH)
            area_sub_areas = {}
            for area in df['area'].unique():
                sub_list = sorted(df[df['area'] == area]['sub_area'].unique().tolist())
                area_sub_areas[area] = sub_list
            known_areas = sorted(list(area_sub_areas.keys()))
            print(f"[+] Cached {len(known_areas)} unique main areas and sub-areas from dataset.")
        except Exception as e:
            print(f"[!] Warning: Could not cache unique locations: {e}")
            
    return True

# ==========================================
# STEP 4: REPORTLAB PDF GENERATOR HELPER
# ==========================================
def generate_prediction_pdf(pred):
    """
    Compiles a clean, professional, single-page house price evaluation report
    using ReportLab platypus elements, aligned with CSE final-year design standards.
    """
    global ml_model_metrics
    
    buffer = io.BytesIO()
    
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )
    story = []
    styles = getSampleStyleSheet()
    
    primary_color = colors.HexColor('#0a0f1d')
    indigo_color = colors.HexColor('#6366f1')
    text_color = colors.HexColor('#1f2937')
    light_bg = colors.HexColor('#f9fafb')
    border_color = colors.HexColor('#e5e7eb')
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        textColor=colors.white,
        alignment=1,
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        textColor=colors.HexColor('#a5b4fc'),
        alignment=1,
        spaceAfter=12
    )
    
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        textColor=primary_color,
        spaceBefore=12,
        spaceAfter=6
    )
    
    body_style = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        textColor=text_color,
        leading=13
    )
    
    body_bold = ParagraphStyle(
        'BodyBoldCustom',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    
    header_data = [
        [Paragraph("BENGALURU HOUSE PRICE EVALUATION REPORT", title_style)],
        [Paragraph("CSE B.Tech Final Year Academic Project Portfolio | Property Valuation Certificate", subtitle_style)]
    ]
    header_table = Table(header_data, colWidths=[540])
    header_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), primary_color),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 14),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMBORDER', (0,0), (-1,-1), 2, indigo_color)
    ]))
    story.append(header_table)
    story.append(Spacer(1, 10))
    
    meta_data = [
        [
            Paragraph(f"<b>Report Reference:</b> VAL-2026-{pred['id']:04d}", body_style),
            Paragraph(f"<b>Evaluation Timestamp:</b> {pred['timestamp']}", ParagraphStyle('RightText', parent=body_style, alignment=2))
        ]
    ]
    meta_table = Table(meta_data, colWidths=[270, 270])
    meta_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LINEBELOW', (0,0), (-1,-1), 0.5, border_color)
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))
    
    main_area_val = pred.get('main_area')
    sub_area_val = pred.get('sub_area')
    if not main_area_val:
        loc_val = pred.get('location', '')
        if loc_val and ' (' in loc_val and loc_val.endswith(')'):
            parts = loc_val.split(' (')
            main_area_val = parts[0]
            sub_area_val = parts[1][:-1]
        else:
            main_area_val = loc_val or 'Bengaluru Average'
            sub_area_val = 'Average'
            
    specs_data = [
        [Paragraph("<b>Property Parameter</b>", body_bold), Paragraph("<b>Input Specification Details</b>", body_bold)],
        [Paragraph("Main Area", body_style), Paragraph(main_area_val, body_bold)],
        [Paragraph("Sub-Area", body_style), Paragraph(sub_area_val, body_bold)],
        [Paragraph("Total Property Area (Square Feet)", body_style), Paragraph(f"{pred['area']:,.2f} sqft", body_style)],
        [Paragraph("Bedrooms Configuration (BHK)", body_style), Paragraph(f"{pred['bhk']} BHK", body_style)],
        [Paragraph("Bathrooms Configured", body_style), Paragraph(f"{pred['bath']} Bathrooms", body_style)]
    ]
    specs_table = Table(specs_data, colWidths=[240, 300])
    specs_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), border_color),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [light_bg, colors.white]),
        ('GRID', (0,0), (-1,-1), 0.5, border_color),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(specs_table)
    story.append(Spacer(1, 15))
    
    model_rows = [
        [
            Paragraph("<b>Regressor Model</b>", body_bold), 
            Paragraph("<b>R² Accuracy</b>", body_bold),
            Paragraph("<b>Estimated Price</b>", body_bold),
            Paragraph("<b>Evaluation Role</b>", body_bold)
        ]
    ]
    
    models_info = [
        ('Linear Regression', 'lr', pred['price_lr']),
        ('Decision Tree Regressor', 'dt', pred['price_dt']),
        ('Random Forest Regressor', 'rf', pred['price_rf'])
    ]
    
    for label, key, val in models_info:
        is_best = (pred['model_used'] == key)
        status = "★ Selected Best Model" if is_best else "Secondary Reference"
        bg_col = colors.white
        text_weight_style = body_bold if is_best else body_style
        
        r2_score_str = "N/A"
        if ml_model_metrics and key in ml_model_metrics:
            r2_score_str = f"{ml_model_metrics[key]['r2'] * 100:.2f}%"
            
        model_rows.append([
            Paragraph(label, text_weight_style),
            Paragraph(r2_score_str, text_weight_style),
            Paragraph(f"₹ {val:,.2f} Lakhs", text_weight_style),
            Paragraph(status, text_weight_style)
        ])
        
    model_table = Table(model_rows, colWidths=[150, 90, 140, 160])
    
    best_row_idx = 1
    if pred['model_used'] == 'dt':
        best_row_idx = 2
    elif pred['model_used'] == 'rf':
        best_row_idx = 3
        
    model_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), border_color),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, light_bg]),
        ('GRID', (0,0), (-1,-1), 0.5, border_color),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
        ('BACKGROUND', (0, best_row_idx), (-1, best_row_idx), colors.HexColor('#e6fffa')), 
    ]))
    story.append(model_table)
    story.append(Spacer(1, 15))
    
    best_model_name = "Linear Regression"
    if pred['model_used'] == 'rf':
        best_model_name = "Random Forest Regressor"
    elif pred['model_used'] == 'dt':
        best_model_name = "Decision Tree Regressor"
        
    callout_data = [
        [
            Paragraph(f"<font size=10 color='#1f2937'><b>Final Valuation Summary:</b></font><br/>"
                      f"Based on validation criteria, the **{best_model_name}** "
                      f"pipeline is selected as the primary estimator. The calculated property price is:", body_style),
            Paragraph(f"<font size=15 color='#10b981'><b>₹ {pred['predicted_price']:,.2f} Lakhs</b></font><br/>"
                      f"<font size=8 color='#6b7280'>INR {pred['predicted_price'] * 100000:,.2f}</font>", ParagraphStyle('CalloutVal', alignment=2))
        ]
    ]
    callout_table = Table(callout_data, colWidths=[370, 170])
    callout_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f0f9ff')), 
        ('BOX', (0,0), (-1,-1), 1.2, colors.HexColor('#bae6fd')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 10),
        ('BOTTOMPADDING', (0,0), (-1,-1), 10),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
    ]))
    story.append(callout_table)
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("3. Academic Validation & Methodology Notes", section_heading))
    disclaimer_text = (
        "This evaluation certificate was automatically generated from data registers compiled in the B.Tech CSE Final Year "
        "Project workspace. Models are calibrated using a 10,000-listing Bengaluru housing dataset built from real geographical "
        "rate weights. Linear Regression outperforms other classifiers (~89.2% R²) because dataset generator coefficients are "
        "defined linearly. Non-linear models represent step-approximations of these boundaries. "
        "This document is for academic demonstration purposes only."
    )
    story.append(Paragraph(disclaimer_text, ParagraphStyle('Disclaimer', parent=body_style, fontSize=7.5, textColor=colors.HexColor('#6b7280'), leading=10)))
    
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# ==========================================
# STEP 5: LANDING PAGE ROUTE
# ==========================================
@app.route('/', methods=['GET'])
def index():
    """
    Renders the homepage.
    """
    global known_areas, area_sub_areas, ml_model_metrics, ml_model_best
    
    if ml_model_lr is None or not known_areas:
        load_saved_model()
                
    return render_template(
        'index.html', 
        areas=known_areas,
        area_sub_areas=area_sub_areas,
        metrics=ml_model_metrics, 
        best_model=ml_model_best
    )

# ==========================================
# STEP 6: PREDICT PRICE ROUTE
# ==========================================
@app.route('/predict', methods=['POST'])
def predict():
    """
    Receives JSON input containing house details, executes validations,
    runs predictions on all 3 models, logs to SQLite (attaches session user_id if logged in),
    and returns comparison metrics.
    """
    global ml_model_lr, ml_model_dt, ml_model_rf, ml_model_metrics, ml_model_best, known_areas, area_sub_areas
    
    if ml_model_lr is None:
        if not load_saved_model():
            return jsonify({'error': 'Machine learning models are not available. Please check server logs.'}), 500
            
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
            
        area_raw = data.get('area')
        sub_area_raw = data.get('sub_area')
        total_sqft_raw = data.get('total_sqft')
        bhk_raw = data.get('bhk')
        bath_raw = data.get('bath')
        property_type_raw = data.get('property_type')
        
        # Backward compatibility layer: if 'location' is provided instead of 'area'/'sub_area'
        if not area_raw and data.get('location'):
            loc_val = str(data.get('location')).strip()
            if ' (' in loc_val and loc_val.endswith(')'):
                parts = loc_val.split(' (')
                area_raw = parts[0]
                sub_area_raw = parts[1][:-1]
            else:
                area_raw = loc_val
                sub_area_raw = 'Average'
                
        # Parse property_type
        if not property_type_raw and data.get('type'):
            property_type_raw = data.get('type')
        property_type = str(property_type_raw).strip() if property_type_raw else 'Apartment'
        
        valid_types = ['Apartment', 'Villa', 'Independent House', 'Commercial Property']
        if property_type not in valid_types:
            matches = difflib.get_close_matches(property_type, valid_types, n=1, cutoff=0.6)
            if matches:
                property_type = matches[0]
            else:
                property_type = 'Apartment'
                
        if area_raw is None or total_sqft_raw is None or bhk_raw is None or bath_raw is None:
            return jsonify({'error': 'All fields (area, bedrooms, bathrooms) are required.'}), 400
            
        try:
            area_name = str(area_raw).strip()
            sub_area_name = str(sub_area_raw).strip() if sub_area_raw else 'Average'
            total_sqft = float(total_sqft_raw)
            bhk = int(bhk_raw)
            bath = int(bath_raw)
        except (ValueError, TypeError):
            return jsonify({'error': 'Invalid format. Area, bedrooms, and bathrooms must be numerical values.'}), 400
            
        if not area_name:
            return jsonify({'error': 'Main area name cannot be empty.'}), 400
            
        if total_sqft < 200 or total_sqft > 10000:
            return jsonify({'error': 'Area must be between 200 and 10,000 sqft.'}), 400
            
        if bhk < 1 or bhk > 10:
            return jsonify({'error': 'Bedrooms (BHK) must be between 1 and 10.'}), 400
            
        if bath < 1 or bath > 10:
            return jsonify({'error': 'Bathrooms must be between 1 and 10.'}), 400
            
        if not known_areas and os.path.exists(DATASET_PATH):
            load_saved_model()
            
        matched_area = area_name
        matched_sub_area = sub_area_name
        message = ""
        
        # 1. Match Main Area
        if area_name in known_areas:
            matched_area = area_name
        else:
            matches = difflib.get_close_matches(area_name, known_areas, n=1, cutoff=0.6)
            if matches:
                matched_area = matches[0]
                message = f"Main Area '{area_name}' not found. Using nearest match '{matched_area}'."
            else:
                matched_area = 'Bengaluru Average'
                matched_sub_area = 'Average'
                message = f"Main Area '{area_name}' not found. Using Bengaluru average pricing."
                
        # 2. Match Sub-Area within the matched main area
        if matched_area != 'Bengaluru Average':
            valid_subs = area_sub_areas.get(matched_area, ['Average'])
            if sub_area_name in valid_subs:
                matched_sub_area = sub_area_name
            else:
                sub_matches = difflib.get_close_matches(sub_area_name, valid_subs, n=1, cutoff=0.6)
                if sub_matches:
                    matched_sub_area = sub_matches[0]
                    msg_prefix = " and " if message else ""
                    message += f"{msg_prefix}Sub-area '{sub_area_name}' not found. Using nearest match '{matched_sub_area}'."
                else:
                    matched_sub_area = 'Average'
                    msg_prefix = " and " if message else ""
                    message += f"{msg_prefix}Sub-area '{sub_area_name}' not found. Using average pricing for '{matched_area}'."
                    
        input_data = pd.DataFrame({
            'area': [matched_area],
            'sub_area': [matched_sub_area],
            'property_type': [property_type],
            'total_sqft': [total_sqft],
            'bath': [bath],
            'bhk': [bhk]
        })
        
        price_lr = ml_model_lr.predict(input_data)[0]
        price_dt = ml_model_dt.predict(input_data)[0]
        price_rf = ml_model_rf.predict(input_data)[0]
        
        price_lr = max(15.0, round(float(price_lr), 2))
        price_dt = max(15.0, round(float(price_dt), 2))
        price_rf = max(15.0, round(float(price_rf), 2))
        
        price_best = price_lr if ml_model_best == 'lr' else price_rf if ml_model_best == 'rf' else price_dt
        
        # Log prediction details to SQLite predictions.db
        db_path = os.path.join(CURRENT_DIR, 'predictions.db')
        new_row_id = -1
        curr_user_id = session.get('user_id')
        
        # Combined location name for backward compatibility rendering in older views
        combined_location = f"{matched_area} ({matched_sub_area})"
        
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            cursor.execute('''
                INSERT INTO predictions (timestamp, location, area, bhk, bath, price_lr, price_dt, price_rf, predicted_price, model_used, user_id, main_area, sub_area, property_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, combined_location, total_sqft, bhk, bath, price_lr, price_dt, price_rf, price_best, ml_model_best, curr_user_id, matched_area, matched_sub_area, property_type))
            conn.commit()
            new_row_id = cursor.lastrowid
            conn.close()
            print(f"[DB] Logged prediction successfully with ID: {new_row_id} for user_id: {curr_user_id}")
        except Exception as db_err:
            print(f"[x] Database logging error: {db_err}")
            
        # 3. Calculate similar property recommendations
        recommendations = []
        try:
            if os.path.exists(DATASET_PATH):
                df_recs = pd.read_csv(DATASET_PATH)
                # Filter by main area first to ensure local relevance
                df_area = df_recs[df_recs['area'] == matched_area]
                if len(df_area) < 5:
                    df_area = df_recs
                
                # Compute weighted distance
                sub_mismatch = (df_area['sub_area'] != matched_sub_area).astype(float)
                type_mismatch = (df_area['property_type'] != property_type).astype(float)
                bhk_diff = (df_area['bhk'] - bhk).abs().astype(float)
                bath_diff = (df_area['bath'] - bath).abs().astype(float)
                sqft_diff = (df_area['total_sqft'] - total_sqft).abs().astype(float)
                
                distance = (
                    sub_mismatch * 1.0 +
                    type_mismatch * 1.5 +
                    bhk_diff * 2.0 +
                    bath_diff * 1.0 +
                    (sqft_diff / 100.0) * 0.5
                )
                
                df_area = df_area.copy()
                df_area['distance'] = distance
                df_area = df_area.sort_values(by='distance')
                
                # Take top 4 similar properties
                top_recs = df_area.head(4)
                for _, row in top_recs.iterrows():
                    recommendations.append({
                        'main_area': str(row['area']),
                        'sub_area': str(row['sub_area']),
                        'property_type': str(row['property_type']),
                        'bhk': int(row['bhk']),
                        'bath': int(row['bath']),
                        'area_sqft': float(row['total_sqft']),
                        'estimated_price': float(row['price'])
                    })
        except Exception as rec_err:
            print(f"[x] Error generating recommendations: {rec_err}")
            
        print(f"[LOG] Request: '{area_name}' ('{sub_area_name}') | Matched: '{matched_area}' ('{matched_sub_area}') | Area: {total_sqft} | BHK: {bhk}")
        
        return jsonify({
            'id': new_row_id,
            'predicted_price': price_best,
            'prices': {
                'lr': price_lr,
                'dt': price_dt,
                'rf': price_rf
            },
            'best_model': ml_model_best,
            'matched_location': combined_location,
            'message': message,
            'recommendations': recommendations
        })
        
    except Exception as e:
        print(f"[x] Error during prediction logic: {e}")
        return jsonify({'error': f'An internal server error occurred: {str(e)}'}), 500

# ==========================================
# STEP 7: USER DASHBOARD ROUTE (STAGE 2)
# ==========================================
@app.route('/dashboard', methods=['GET'])
@login_required
def dashboard():
    """
    Renders the authenticated user's dashboard containing statistics and quick links.
    """
    global ml_model_best
    db_path = os.path.join(CURRENT_DIR, 'predictions.db')
    curr_user_id = session.get('user_id')
    
    total_predictions = 0
    favorite_city = "Bengaluru"  # fallback
    favorite_type = "Apartment"  # fallback
    recent_predictions = []
    
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Get count
        cursor.execute('SELECT COUNT(*) FROM predictions WHERE user_id = ?', (curr_user_id,))
        total_predictions = cursor.fetchone()[0]
        
        # Get favorite city (most frequent, check if any exists)
        cursor.execute('''
            SELECT city FROM predictions 
            WHERE user_id = ? AND city IS NOT NULL AND city != "" 
            GROUP BY city ORDER BY COUNT(*) DESC LIMIT 1
        ''', (curr_user_id,))
        city_row = cursor.fetchone()
        if city_row:
            favorite_city = city_row[0]
            
        # Get favorite type (most frequent, check if any exists)
        cursor.execute('''
            SELECT property_type FROM predictions 
            WHERE user_id = ? AND property_type IS NOT NULL AND property_type != "" 
            GROUP BY property_type ORDER BY COUNT(*) DESC LIMIT 1
        ''', (curr_user_id,))
        type_row = cursor.fetchone()
        if type_row:
            favorite_type = type_row[0]
            
        # Get recent 5 logged records
        cursor.execute('SELECT * FROM predictions WHERE user_id = ? ORDER BY timestamp DESC LIMIT 5', (curr_user_id,))
        rows = cursor.fetchall()
        recent_predictions = [dict(row) for row in rows]
        
        conn.close()
    except Exception as e:
        print(f"[x] Error compiling dashboard stats: {e}")
        
    return render_template(
        'dashboard.html',
        total_predictions=total_predictions,
        favorite_city=favorite_city,
        favorite_type=favorite_type,
        recent_predictions=recent_predictions
    )

# ==========================================
# STEP 8: HISTORY VIEW ROUTE (FILTERED FOR ACTIVE USER)
# ==========================================
@app.route('/history', methods=['GET'])
@login_required
def history():
    """
    Renders the prediction history page.
    Queries prediction logs from SQLite database predictions.db, filtered for the logged-in user.
    """
    global ml_model_best
    
    db_path = os.path.join(CURRENT_DIR, 'predictions.db')
    curr_user_id = session.get('user_id')
    
    history_records = []
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        # Query ONLY predictions for the currently logged-in user
        cursor.execute('SELECT * FROM predictions WHERE user_id = ? ORDER BY timestamp DESC', (curr_user_id,))
        rows = cursor.fetchall()
        conn.close()
        
        for row in rows:
            history_records.append(dict(row))
    except Exception as e:
        print(f"[x] Error fetching history from DB: {e}")
        
    return render_template('history.html', history=history_records, best_model=ml_model_best)

# ==========================================
# STEP 9: EXPORT HISTORY TO CSV ROUTE (FILTERED FOR ACTIVE USER)
# ==========================================
@app.route('/export/csv', methods=['GET'])
@login_required
def export_csv():
    """
    Streams prediction history logs for the logged-in user as a downloadable CSV.
    """
    db_path = os.path.join(CURRENT_DIR, 'predictions.db')
    curr_user_id = session.get('user_id')
    
    dest = io.StringIO()
    writer = csv.writer(dest)
    writer.writerow([
        'ID', 'Timestamp', 'Location', 'Main Area', 'Sub-Area', 'Area (sqft)', 'BHK', 'Bathrooms', 
        'Linear Regression Price (Lakhs)', 'Decision Tree Price (Lakhs)', 
        'Random Forest Price (Lakhs)', 'Final Estimated Price (Lakhs)', 'Model Used'
    ])
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        # Query predictions for the logged-in user
        cursor.execute('''
            SELECT id, timestamp, location, main_area, sub_area, area, bhk, bath, 
                   price_lr, price_dt, price_rf, predicted_price, model_used 
            FROM predictions 
            WHERE user_id = ? 
            ORDER BY timestamp DESC
        ''', (curr_user_id,))
        rows = cursor.fetchall()
        conn.close()
        
        for row in rows:
            row_list = list(row)
            # If main_area is None (for old records), parse it from location
            if row_list[3] is None:
                loc_val = row_list[2]
                if loc_val and ' (' in loc_val and loc_val.endswith(')'):
                    parts = loc_val.split(' (')
                    row_list[3] = parts[0]
                    row_list[4] = parts[1][:-1]
                else:
                    row_list[3] = loc_val or 'Bengaluru Average'
                    row_list[4] = 'Average'
            writer.writerow(row_list)
    except Exception as e:
        print(f"[x] Error building CSV export: {e}")
        
    response = make_response(dest.getvalue())
    response.headers["Content-Disposition"] = "attachment; filename=property_valuation_history.csv"
    response.headers["Content-type"] = "text/csv"
    return response

# ==========================================
# STEP 10: EXPORT SINGLE REPORT TO PDF ROUTE (SECURITY VALIDATION)
# ==========================================
@app.route('/export/pdf/<int:pred_id>', methods=['GET'])
def export_pdf(pred_id):
    """
    Generates and returns a professional single-page house evaluation PDF report
    for a specific prediction log ID belonging to the logged-in user (or if the prediction is a guest query).
    """
    db_path = os.path.join(CURRENT_DIR, 'predictions.db')
    curr_user_id = session.get('user_id') # None if guest
    
    pred = None
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM predictions WHERE id = ?', (pred_id,))
        row = cursor.fetchone()
        conn.close()
        if row:
            pred = dict(row)
    except Exception as e:
        print(f"[x] Error querying prediction ID {pred_id} for PDF: {e}")
        return jsonify({'error': f'Database query error: {str(e)}'}), 500
        
    if not pred:
        return jsonify({'error': f'Prediction record with ID {pred_id} not found.'}), 404
        
    # Security Check: If prediction belongs to a registered user, require active session match
    if pred['user_id'] is not None and pred['user_id'] != curr_user_id:
        return jsonify({'error': 'Unauthorized access to this property valuation report.'}), 403
        
    try:
        pdf_bytes = generate_prediction_pdf(pred)
        response = make_response(pdf_bytes)
        response.headers["Content-Disposition"] = f"attachment; filename=property_valuation_report_VAL_{pred_id:04d}.pdf"
        response.headers["Content-type"] = "application/pdf"
        return response
    except Exception as e:
        print(f"[x] Error during ReportLab PDF compilation: {e}")
        return jsonify({'error': f'PDF generation failed: {str(e)}'}), 500

# ==========================================
# STEP 11: PROPERTY COMPARISON TOOL (STAGE 2)
# ==========================================
@app.route('/compare', methods=['GET'])
@login_required
def compare():
    """
    Renders the property comparison tool page (protected).
    """
    global known_areas, area_sub_areas
    if ml_model_lr is None or not known_areas:
        load_saved_model()
    return render_template('compare.html', areas=known_areas, area_sub_areas=area_sub_areas)

# ==========================================
# STEP 12: USER AUTHENTICATION ROUTES (STAGE 1)
# ==========================================
@app.route('/register', methods=['GET', 'POST'])
def register():
    """
    Handles new user account registration, including duplicate checks and password hashing.
    """
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        email = request.form.get('email', '').strip()
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        
        if not (full_name and email and username and password and confirm_password):
            flash("All fields are required.", "error")
            return render_template('register.html')
            
        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return render_template('register.html')
            
        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
            return render_template('register.html')
            
        if len(username) < 3:
            flash("Username must be at least 3 characters long.", "error")
            return render_template('register.html')
            
        db_path = os.path.join(CURRENT_DIR, 'predictions.db')
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            if cursor.fetchone():
                flash("Username is already taken.", "error")
                conn.close()
                return render_template('register.html')
                
            cursor.execute('SELECT id FROM users WHERE email = ?', (email,))
            if cursor.fetchone():
                flash("Email address is already registered.", "error")
                conn.close()
                return render_template('register.html')
                
            password_hash = generate_password_hash(password)
            created_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            cursor.execute('''
                INSERT INTO users (full_name, email, username, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (full_name, email, username, password_hash, created_at))
            conn.commit()
            conn.close()
            
            flash("Registration successful! Please login below.", "success")
            return redirect(url_for('login'))
        except Exception as e:
            flash(f"An error occurred during registration: {e}", "error")
            
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """
    Handles user login, validates credentials, and maintains cookie sessions.
    Redirects to dashboard upon successful login.
    """
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username_or_email = request.form.get('username_or_email', '').strip()
        password = request.form.get('password', '')
        
        if not (username_or_email and password):
            flash("Please enter all credentials.", "error")
            return render_template('login.html')
            
        db_path = os.path.join(CURRENT_DIR, 'predictions.db')
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM users WHERE username = ? OR email = ?', (username_or_email, username_or_email))
            user = cursor.fetchone()
            conn.close()
            
            if user and check_password_hash(user['password_hash'], password):
                session['user_id'] = user['id']
                session['username'] = user['username']
                session['full_name'] = user['full_name']
                
                flash(f"Welcome back, {user['full_name']}!", "success")
                return redirect(url_for('dashboard'))
            else:
                flash("Invalid username/email or password.", "error")
        except Exception as e:
            flash(f"An error occurred during login: {e}", "error")
            
    return render_template('login.html')

@app.route('/logout', methods=['GET'])
def logout():
    """
    Logs out user by clearing the session memory.
    """
    session.clear()
    flash("You have been logged out successfully.", "success")
    return redirect(url_for('login'))

# ==========================================
# STEP 13: PROPERTY SEARCH & FILTER SYSTEM
# ==========================================
@app.route('/search', methods=['GET'])
def search():
    """
    Renders the property search page and handles dynamic filtering on dataset.csv.
    """
    global known_areas, area_sub_areas
    if ml_model_lr is None or not known_areas:
        load_saved_model()
        
    main_area = request.args.get('main_area', '').strip()
    sub_area = request.args.get('sub_area', '').strip()
    property_type = request.args.get('property_type', '').strip()
    bhk = request.args.get('bhk', '').strip()
    bath = request.args.get('bath', '').strip()
    min_price = request.args.get('min_price', '').strip()
    max_price = request.args.get('max_price', '').strip()
    sort_by = request.args.get('sort_by', '').strip()
    
    # Log search audit record to SQLite search_logs if any filter was specified
    if main_area or sub_area or property_type or bhk or bath or min_price or max_price:
        db_path = os.path.join(CURRENT_DIR, 'predictions.db')
        curr_user_id = session.get('user_id')
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            bhk_val = int(bhk) if bhk and bhk.isdigit() else None
            bath_val = int(bath) if bath and bath.isdigit() else None
            min_p_val = float(min_price) if min_price else None
            max_p_val = float(max_price) if max_price else None
            
            cursor.execute('''
                INSERT INTO search_logs (timestamp, user_id, main_area, sub_area, property_type, bhk, bath, min_price, max_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, curr_user_id, main_area or None, sub_area or None, property_type or None, bhk_val, bath_val, min_p_val, max_p_val))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[x] Error logging search: {e}")
            
    results = []
    try:
        if os.path.exists(DATASET_PATH):
            df = pd.read_csv(DATASET_PATH)
            
            # Apply filters
            if main_area:
                df = df[df['area'] == main_area]
            if sub_area and sub_area != 'Average':
                df = df[df['sub_area'] == sub_area]
            if property_type:
                df = df[df['property_type'] == property_type]
            if bhk:
                df = df[df['bhk'] == int(bhk)]
            if bath:
                df = df[df['bath'] == int(bath)]
            if min_price:
                df = df[df['price'] >= float(min_price)]
            if max_price:
                df = df[df['price'] <= float(max_price)]
                
            # Apply sorting
            if sort_by == 'price_asc':
                df = df.sort_values(by='price', ascending=True)
            elif sort_by == 'price_desc':
                df = df.sort_values(by='price', ascending=False)
            elif sort_by == 'bhk':
                df = df.sort_values(by='bhk', ascending=False)
            elif sort_by == 'bath':
                df = df.sort_values(by='bath', ascending=False)
                
            df_display = df.head(100)
            for _, row in df_display.iterrows():
                results.append({
                    'area': str(row['area']),
                    'sub_area': str(row['sub_area']),
                    'property_type': str(row['property_type']),
                    'total_sqft': float(row['total_sqft']),
                    'bhk': int(row['bhk']),
                    'bath': int(row['bath']),
                    'price': float(row['price'])
                })
    except Exception as e:
        print(f"[x] Error filtering search properties: {e}")
        
    return render_template(
        'search.html',
        areas=known_areas,
        area_sub_areas=area_sub_areas,
        results=results,
        filters={
            'main_area': main_area,
            'sub_area': sub_area,
            'property_type': property_type,
            'bhk': bhk,
            'bath': bath,
            'min_price': min_price,
            'max_price': max_price,
            'sort_by': sort_by
        }
    )

# ==========================================
# STEP 14: PRICE TRENDS ANALYTICS
# ==========================================
@app.route('/trends', methods=['GET'])
def trends():
    """
    Renders the Price Trends Page.
    """
    global known_areas
    if ml_model_lr is None or not known_areas:
        load_saved_model()
        
    selected_area = request.args.get('area', '').strip()
    if not selected_area and known_areas:
        selected_area = 'Whitefield' if 'Whitefield' in known_areas else known_areas[0]
        
    if selected_area not in known_areas:
        selected_area = known_areas[0]
        
    from model import get_area_baseline
    import hashlib
    baseline_rate = get_area_baseline(selected_area)
    
    h = int(hashlib.md5(selected_area.encode('utf-8')).hexdigest(), 16)
    cagr = 0.06 + (h % 5) / 100.0
    
    rates = []
    years = [2021, 2022, 2023, 2024, 2025, 2026]
    for i in range(5, -1, -1):
        rate = baseline_rate / ((1 + cagr) ** i)
        variation = 1.0 + (((h + i) % 7) - 3) / 100.0
        rates.append(round(rate * variation, 2))
        
    avg_growth = ((rates[-1] - rates[0]) / rates[0]) * 100
    highest_trend = max(rates)
    lowest_trend = min(rates)
    
    return render_template(
        'trends.html',
        areas=known_areas,
        selected_area=selected_area,
        years=years,
        rates=rates,
        avg_growth=round(avg_growth, 2),
        highest_trend=round(highest_trend, 2),
        lowest_trend=round(lowest_trend, 2)
    )

@app.route('/api/trends', methods=['GET'])
def api_trends():
    """
    JSON API for dynamic price trends chart.
    """
    area = request.args.get('area', '').strip()
    if not area:
        return jsonify({'error': 'Area parameter is required.'}), 400
        
    global known_areas
    if area not in known_areas:
        return jsonify({'error': f'Unknown area: {area}'}), 404
        
    from model import get_area_baseline
    import hashlib
    baseline_rate = get_area_baseline(area)
    
    h = int(hashlib.md5(area.encode('utf-8')).hexdigest(), 16)
    cagr = 0.06 + (h % 5) / 100.0
    
    rates = []
    years = [2021, 2022, 2023, 2024, 2025, 2026]
    for i in range(5, -1, -1):
        rate = baseline_rate / ((1 + cagr) ** i)
        variation = 1.0 + (((h + i) % 7) - 3) / 100.0
        rates.append(round(rate * variation, 2))
        
    avg_growth = ((rates[-1] - rates[0]) / rates[0]) * 100
    highest_trend = max(rates)
    lowest_trend = min(rates)
    
    return jsonify({
        'area': area,
        'years': years,
        'rates': rates,
        'avg_growth': round(avg_growth, 2),
        'highest_trend': round(highest_trend, 2),
        'lowest_trend': round(lowest_trend, 2)
    })

# ==========================================
# STEP 15: SIMPLE READ-ONLY ADMIN DASHBOARD
# ==========================================
@app.route('/admin', methods=['GET'])
@login_required
def admin():
    """
    Renders the read-only Admin Dashboard.
    """
    global ml_model_metrics, ml_model_best
    
    db_path = os.path.join(CURRENT_DIR, 'predictions.db')
    
    total_users = 0
    total_predictions = 0
    total_searches = 0
    popular_areas = []
    popular_types = []
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 1. Total Registered Users
        cursor.execute('SELECT COUNT(*) FROM users')
        total_users = cursor.fetchone()[0]
        
        # 2. Total Predictions
        cursor.execute('SELECT COUNT(*) FROM predictions')
        total_predictions = cursor.fetchone()[0]
        
        # 3. Total Searches
        cursor.execute('SELECT COUNT(*) FROM search_logs')
        total_searches = cursor.fetchone()[0]
        
        # 4. Most Popular Areas
        cursor.execute('''
            SELECT main_area, COUNT(*) as cnt FROM predictions 
            WHERE main_area IS NOT NULL AND main_area != ""
            GROUP BY main_area 
            ORDER BY cnt DESC LIMIT 5
        ''')
        popular_areas = [{'area': row[0], 'count': row[1]} for row in cursor.fetchall()]
        
        if len(popular_areas) < 3:
            cursor.execute('''
                SELECT main_area, COUNT(*) as cnt FROM search_logs
                WHERE main_area IS NOT NULL AND main_area != ""
                GROUP BY main_area
                ORDER BY cnt DESC LIMIT 5
            ''')
            popular_areas = [{'area': row[0], 'count': row[1]} for row in cursor.fetchall()]
            
        # 5. Most Popular Property Types
        cursor.execute('''
            SELECT property_type, COUNT(*) as cnt FROM predictions
            WHERE property_type IS NOT NULL AND property_type != ""
            GROUP BY property_type
            ORDER BY cnt DESC LIMIT 4
        ''')
        popular_types = [{'type': row[0], 'count': row[1]} for row in cursor.fetchall()]
        
        if not popular_types:
            cursor.execute('''
                SELECT property_type, COUNT(*) as cnt FROM search_logs
                WHERE property_type IS NOT NULL AND property_type != ""
                GROUP BY property_type
                ORDER BY cnt DESC LIMIT 4
            ''')
            popular_types = [{'type': row[0], 'count': row[1]} for row in cursor.fetchall()]
            
        if not popular_types:
            popular_types = [
                {'type': 'Apartment', 'count': 0},
                {'type': 'Independent House', 'count': 0},
                {'type': 'Villa', 'count': 0},
                {'type': 'Commercial Property', 'count': 0}
            ]
            
        conn.close()
    except Exception as e:
        print(f"[x] Error querying admin statistics: {e}")
        
    return render_template(
        'admin.html',
        total_users=total_users,
        total_predictions=total_predictions,
        total_searches=total_searches,
        popular_areas=popular_areas,
        popular_types=popular_types,
        metrics=ml_model_metrics,
        best_model=ml_model_best
    )

# ==========================================
# MAIN EXECUTION BLOCK
# ==========================================
if __name__ == '__main__':
    load_saved_model()
    
    print("[*] Starting Flask Development Server...")
    app.run(host='127.0.0.1', port=5000, debug=True)
