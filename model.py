# model.py
# This script handles:
# 1. Generating a clean, realistic Bengaluru house price dataset (dataset.csv) with Area/Sub-Area hierarchy
# 2. Preprocessing the data (One-Hot Encoding for both Main Area and Sub-Area)
# 3. Training multiple ML models: Linear Regression, Decision Tree, and Random Forest
# 4. Evaluating accuracy metrics (R2, MAE, RMSE) and generating a feature importance chart
# 5. Saving the trained pipelines and comparative metrics to model.pkl using pickle

import os
import pickle
import numpy as np
import pandas as pd
import hashlib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

# Set matplotlib backend to Agg for headless plotting (server safe)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: DEFINE GEOGRAPHICAL CONFIGURATIONS
# ==========================================

# 200 real main areas in Bengaluru (comprehensive coverage)
MAIN_AREAS = sorted([
    'Abbigere', 'AECS Layout', 'Agara', 'Akshaya Nagar', 'Allalasandra',
    'Amruthahalli', 'Ananth Nagar', 'Anekal', 'Anjanapura', 'Arekere',
    'Ashok Nagar', 'Austin Town', 'Babusapalya', 'Bagalur', 'Bagalakunte',
    'Balagere', 'Banashankari', 'Banaswadi', 'Bannerghatta', 'Bannerghatta Road',
    'Basavanagudi', 'Basaveshwaranagar', 'Battarahalli', 'Begur', 'Begur Road',
    'Belathur', 'Bellandur', 'Benson Town', 'Bhattarahalli', 'Bidadi',
    'Bikkanahalli', 'Bilwardahalli', 'Binny Layout', 'Bommanahalli', 'Bommasandra',
    'Borewell Road', 'BTM Layout', 'Brookefield', 'Budigere', 'Budigere Cross',
    'Byatarayanapura', 'Byrathi', 'Carmelaram', 'CV Raman Nagar', 'Chamrajpet',
    'Chandra Layout', 'Channasandra', 'Chikka Banaswadi', 'Chikkajala', 'Chikkalasandra',
    'Chikbanavara', 'Chickpet', 'Chokkanahalli', 'Commercial Street', 'Cooke Town',
    'Cottonpet', 'Cox Town', 'Cunningham Road', 'Dasarahalli', 'Deepanjali Nagar',
    'Devanahalli', 'Devasandra', 'Dodanekundi', 'Doddaballapur', 'Doddaballapur Road',
    'Doddabommasandra', 'Dollars Colony', 'Domlur', 'ECC Road', 'Electronic City',
    'Fraser Town', 'GM Palya', 'Ganga Nagar', 'Geddalahalli', 'Girinagar',
    'Gokula Extension', 'Gottigere', 'Govindaraja Nagar', 'Gubbalala', 'Gunjur',
    'HAL Layout', 'Hampinagar', 'Haralur', 'Haralur Road', 'Harlur',
    'HBR Layout', 'Hebbal', 'Hebbal Kempapura', 'Hennur', 'Hennur Road',
    'Hesaraghatta', 'Hesaraghatta Road', 'High Grounds', 'Hoodi', 'Hope Farm',
    'Horamavu', 'Hosakerehalli', 'Hosa Road', 'Hosur Road', 'HRBR Layout',
    'HSR Layout', 'Hulimavu', 'Immadihalli', 'Indiranagar', 'Infantry Road',
    'Ittamadu', 'Jagajeevanram Nagar', 'Jakkarasandra', 'Jakkur', 'Jakkur Plantation',
    'Jalahalli', 'Jalahalli East', 'Jalahalli West', 'Jayanagar', 'Jeevanbheemanagar',
    'Jnana Bharathi', 'JP Nagar', 'Judicial Layout', 'Kadugodi', 'Kaggadasapura',
    'Kalasipalyam', 'Kalena Agrahara', 'Kalyan Nagar', 'Kammanahalli', 'Kammasandra',
    'Kanakapura', 'Kanakapura Road', 'Kannamangala', 'Kasavanahalli', 'Kasturi Nagar',
    'Kathriguppe', 'Kengeri', 'Kengeri Satellite Town', 'Kodigehalli', 'Kogilu',
    'Kogilu Cross', 'Koramangala', 'Kothanur', 'KR Puram', 'Kudlu',
    'Kudlu Gate', 'Kumaraswamy Layout', 'Kumara Park East', 'Kumara Park West', 'Kundalahalli',
    'Kurubarahalli', 'Laggere', 'Lalbagh Road', 'Langford Town', 'Lavelle Road',
    'Lottegollahalli', 'Madiwala', 'Magadi Road', 'Mahadevapura', 'Mahalakshmi Layout',
    'Majestic', 'Malleshwaram', 'Malleshpalya', 'Marathahalli', 'Marthahalli',
    'Mathikere', 'MG Road', 'Munnekollal', 'Murugeshpalya', 'Mysore Road',
    'Nagarbhavi', 'Nagawara', 'Nallurhalli', 'Nandini Layout', 'Nayandahalli',
    'Nelamangala', 'New BEL Road', 'OMBR Layout', 'Padmanabhanagar', 'Pai Layout',
    'Palace Road', 'Panathur', 'Peenya', 'Prashanth Nagar', 'Rajanukunte',
    'Rajajinagar', 'Ramamurthy Nagar', 'Residency Road', 'Richards Town', 'Richmond Town',
    'RMV Extension', 'RMV 2nd Stage', 'RPC Layout', 'RT Nagar', 'Sadashivanagar',
    'Sahakar Nagar', 'Sampangiram Nagar', 'Sanjay Nagar', 'Sankey Road', 'Sarjapur',
    'Sarjapur Road', 'Seshadripuram', 'Shanti Nagar', 'Shivajinagar', 'Singasandra',
    'Somanahalli', 'Srinagar', 'Subramanyapura', 'Sudhama Nagar', 'Tavarekere',
    'TC Palya', 'TC Palya Road', 'Thanisandra', 'Thanisandra Main Road', 'Thippasandra',
    'Tin Factory', 'Turuvehalli', 'Ulsoor', 'Ullal Upnagar', 'Uttarahalli',
    'Varthur', 'Varthur Road', 'Vasanth Nagar', 'Vidyaranyapura', 'Vignana Nagar',
    'Vijayanagar', 'Vimanapura', 'Wilson Garden', 'Whitefield', 'Yelahanka',
    'Yelahanka New Town', 'Yeshwanthpur', 'Bengaluru Average'
])

def get_sub_areas_for_area(area):
    """
    Returns a sorted list of 20-25 real/realistic sub-areas for a given main area.
    Ensures 'Average' is always present as the baseline.
    """
    if area == 'Bengaluru Average':
        return ['Average']
        
    famous_subs = {
        'Whitefield': [
            'Average', 'ECC Road', 'Hope Farm', 'ITPL', 'Kadugodi', 
            'Nallurhalli', 'Hoodi', 'Channasandra', 'Borewell Road', 'Immadihalli', 
            'Varthur Road', 'Palm Meadows', 'Siddapura', 'Tubarahalli', 'Pattandur Agrahara', 
            'Gandhipuram', 'Seegehalli', 'Sonnenahalli', 'Kannamangala', 'Belathur', 
            'Varthur', 'Gunjur', 'Ramagondanahalli', 'Inner Circle', 'Outer Circle'
        ],
        'Koramangala': [
            'Average', '1st Block', '2nd Block', '3rd Block', '4th Block', 
            '5th Block', '6th Block', '7th Block', '8th Block', '9th Block', 
            'National Games Village', 'ST Bed Layout', 'Koramangala Valley', 'Wipro Park Road', 'Sony World Signal Zone', 
            'Ejipura', 'Venkatapura', 'Jakkasandra', 'Madiwala', 'Tavarekere', 
            'Paschim Vihar', 'Koramangala Extension', 'Shinivagalu', 'Ashwini Layout', 'Teacher\'s Colony'
        ],
        'HSR Layout': [
            'Average', 'Sector 1', 'Sector 2', 'Sector 3', 'Sector 4', 
            'Sector 5', 'Sector 6', 'Sector 7', 'Teacher\'s Colony', 'Venkatapura', 
            'Somasundrapalya', 'Reliable Lakedew Residency', 'Freedom Fighters Colony', 'HSR Club Road', 'Parangi Palya', 
            'Agara Lake Road', 'Munivenkatappa Layout', 'Mangammanapalya', 'Kudlu Gate', 'Singasandra', 
            'Bommanahalli', 'Sector 8', 'HSR Phase 1', 'HSR Layout Extension', 'Haralur Road'
        ],
        'Jayanagar': [
            'Average', '1st Block', '2nd Block', '3rd Block', '4th Block', 
            '5th Block', '6th Block', '7th Block', '8th Block', '9th Block', 
            'Tilak Nagar', 'Pattabhirama Nagar', 'Byrasandra', 'Madhavan Park Area', 'Ashoka Pillar Zone', 
            'Jayanagar East', 'Jayanagar West', 'Jayanagar South', 'Raghavendra Colony', 'Someshwara Layout', 
            'Shakambari Nagar', 'Yediyur', 'Rose Garden', 'LIC Colony', 'Shalini Ground Area'
        ],
        'JP Nagar': [
            'Average', 'Phase 1', 'Phase 2', 'Phase 3', 'Phase 4', 
            'Phase 5', 'Phase 6', 'Phase 7', 'Phase 8', 'Phase 9', 
            'Dollar Layout', 'Sarakki', 'Rose Garden', 'JP Nagar East', 'JP Nagar West', 
            'JP Nagar South', 'RBI Layout', 'Panduranga Nagar', 'Bank Officers Colony', 'Puttenahalli', 
            'Yelachenahalli', 'Jaraganahalli', 'Chunchgatta', 'Silicon Town', 'Brigade Millennium Zone'
        ],
        'Indiranagar': [
            'Average', '1st Stage', '2nd Stage', 'Double Road', '100 Feet Road', 
            'HAL 2nd Stage', 'Defense Colony', 'Jeevanbheemanagar', 'New Thippasandra', 'Doopanahalli', 
            'Kodihalli', 'Appareddy Palya', 'Eshwara Layout', 'Mottappa Layout', 'Michael Palya', 
            'Binny Layout', 'HAL 3rd Stage', 'Old Madras Road', 'Indira Nagar Club Area', 'Defence Colony Extension', 
            'Binnamangala', 'Geethanjali Layout', 'Lakshmipuram', 'Hoysala Nagar', 'CMH Road'
        ],
        'Hebbal': [
            'Average', 'Kempapura', 'Coffee Board Layout', 'Hebbal Valley', 'Amruthahalli', 
            'Ganganagar', 'RT Nagar', 'Hebbal Kempapura', 'Manorayana Palya', 'Cholourpalya', 
            'Veerannapalya', 'Hebbal Lake Road', 'Pampa Extension', 'Military Compound Area', 'Hebbal Gardens', 
            'Vinayaka Layout', 'Anand Nagar', 'JC Nagar', 'RT Nagar Extension', 'Ganganagar East', 
            'Ganganagar West', 'Dollars Colony Hebbal', 'RMV 2nd Stage Extension', 'Lottegollahalli', 'Bhadrappa Layout'
        ],
        'Yelahanka': [
            'Average', 'New Town', 'Old Town', 'Satellite Town', 'Kogilu', 
            'Attur', 'Judicial Layout', 'Bagalur Road', 'Allalasandra', 'Jakkur', 
            'RMZ Galleria Zone', 'Bettahalasur', 'Agrahara Layout', 'Vidyaranyapura', 'Kogilu Cross', 
            'Maruthi Nagar', 'Nehru Nagar', 'Ananthapura', 'Seshadripuram College Road', 'Kenchenahalli', 
            'Doddaballapur Road', 'Chikkajala', 'Kogilu Layout', 'Yelahanka Heights', 'Singanayakanahalli'
        ],
        'Rajajinagar': [
            'Average', '1st Block', '2nd Block', '3rd Block', '4th Block', 
            'Industrial Town', 'Prakash Nagar', 'Basaveshwaranagar', 'Rajajinagar Entrance', 'Subramanya Nagar', 
            'Gayathri Nagar', 'Ram Mandir Area', 'ESI Hospital Road', 'Mariappa Circle', 'Rajajinagar 5th Block', 
            'Rajajinagar 6th Block', 'Rajajinagar 7th Block', 'West of Chord Road', 'Mahalakshmipuram', 'Mahalakshmi Layout', 
            'Nandini Layout', 'Kurubarahalli', 'Shankar Matt Area', 'Kamala Nagar', 'Basaveshwaranagar 3rd Stage'
        ],
        'Malleshwaram': [
            'Average', '18th Cross', '15th Cross', 'Sampige Road', 'Margosa Road', 
            'Malleshwaram West', 'Sadashivanagar', 'Vyalikaval', 'Kumara Park West', 'Kumara Park East', 
            'Sankey Tank Area', 'Malleshwaram East', '11th Cross', '13th Cross', 'Malleshwaram Link Road', 
            'Central Zone', 'Pipeline Road', 'Guttahalli', 'Seshadripuram', 'High Grounds', 
            'Palace Guttahalli', 'Subramanya Nagar', 'Gayathri Nagar', 'Ramachandrapuram', 'Yeshwanthpur Boundary'
        ],
        'Banashankari': [
            'Average', '1st Stage', '2nd Stage', '3rd Stage', '5th Stage', 
            '6th Stage', 'Katriguppe', 'Girinagar', 'Padmanabhanagar', 'Kumaraswamy Layout', 
            'Uttarahalli', 'Chikkalasandra', 'Subramanyapura', 'Hosakerehalli', 'Ittamadu', 
            'Banashankari 3rd Stage Extension', 'Kathriguppe East', 'Kathriguppe West', 'Srinagar', 'Hanumantha Nagar', 
            'Vidyapeetha Circle', 'Dwaraka Nagar', 'Poornapragna Layout', 'ISRO Layout', 'Chennammanakere Achukattu'
        ],
        'BTM Layout': [
            'Average', '1st Stage', '2nd Stage', 'Madiwala', 'Tavarekere', 
            'Silk Board', 'NS Palya', 'BTM 1st Stage Extension', 'BTM 2nd Stage Extension', 'Kuvempu Nagar', 
            'Udupi Garden', 'BTM Lake Road', 'Maruti Nagar', 'Old Madiwala', 'Dollar Scheme Colony', 
            'Stage 2 Block A', 'Stage 2 Block B', 'Stage 2 Block C', 'Stage 2 Block D', 'SG Palya', 
            'Christ University Area', 'Venkateshwara Layout', 'Sudguntepalya', 'Kaveri Layout', 'BTM Layout 4th Stage'
        ],
        'Electronic City': [
            'Average', 'Phase 1', 'Phase 2', 'Doddathogur', 'Neeladri Nagar', 
            'Shikaripalya', 'Konappana Agrahara', 'E-City Phase 1 Extension', 'E-City Phase 2 Extension', 'Wipro Gate Area', 
            'Infosys Campus Zone', 'Gollahalli', 'Bettadasanapura', 'Kammasandra', 'Ananth Nagar', 
            'Hebbagodi', 'Singasandra Boundary', 'Shantipura', 'Veerasandra', 'Huskur Road', 
            'Celebrity Paradise Layout', 'Concorde Manhattan Area', 'Electronic City Phase 3', 'Doddathogur Road', 'Neeladri Road'
        ],
        'Sarjapur Road': [
            'Average', 'Bellandur', 'Kaikondrahalli', 'Kasavanahalli', 'Haralur', 
            'Harlur', 'Carmelaram', 'Doddakannelli', 'Kodathi', 'Halanayakanahalli', 
            'Rainbow Drive Layout', 'Wipro Railway Crossing Road', 'Kasavanahalli Lake Road', 'Harlur Lake Road', 'HSR Sector 2 Boundary', 
            'Sompura', 'Yamare', 'Kada Agrahara', 'Mullur', 'Chikkakannelli', 
            'Doddakannelli Road', 'Carmelaram Road', 'Janatha Colony', 'Green Glen Layout Area', 'Sobha Jasmine Zone'
        ]
    }
    
    if area in famous_subs:
        return sorted(list(set(famous_subs[area])))
        
    # Programmatic generator using deterministic hashing of main area name
    h = int(hashlib.md5(area.encode('utf-8')).hexdigest(), 16)
    
    # Decide count of sub-areas: between 20 and 25
    num_subs = 20 + (h % 6) # 20, 21, 22, 23, 24, 25
    
    # List of realistic Bengaluru sub-area terms (45 items)
    suffixes = [
        '1st Block', '2nd Block', '3rd Block', '4th Block', '5th Block',
        '6th Block', '7th Block', '8th Block', '9th Block', '10th Block',
        '1st Stage', '2nd Stage', '3rd Stage', '4th Stage', '5th Stage',
        'Sector 1', 'Sector 2', 'Sector 3', 'Sector 4', 'Sector 5',
        'Phase 1', 'Phase 2', 'Phase 3', 'Phase 4', 'Phase 5',
        '1st Cross', '2nd Cross', '3rd Cross', '4th Cross', '5th Cross',
        'Layout', 'Extension', 'Main Road', 'Double Road', 'Inner Ring Road',
        'Industrial Area', 'Girinagar', 'Teacher\'s Layout', 'VGP Layout', 'HUDCO Layout',
        'Green Glen Layout', 'Dollars Colony', 'Defense Colony', 'OMBR Layout', 'HRBR Layout'
    ]
    
    # Select num_subs unique suffixes deterministically
    selected_suffixes = []
    idx = h
    while len(selected_suffixes) < num_subs:
        suffix = suffixes[idx % len(suffixes)]
        if suffix not in selected_suffixes:
            selected_suffixes.append(suffix)
        idx += 1
        
    sub_areas = ['Average'] + selected_suffixes
    return sorted(list(set(sub_areas)))

# Baseline prices for top 30 most famous areas
FAMOUS_AREA_BASELINES = {
    'Lavelle Road': 24000, 'Sadashivanagar': 22000, 'MG Road': 21000, 'Brigade Road': 20500,
    'Cunningham Road': 20000, 'Richmond Town': 19500, 'Langford Town': 18500, 'Vasanth Nagar': 18000,
    'Residency Road': 19000, 'Commercial Street': 16500, 'Ulsoor': 14500, 'Domlur': 13500,
    'Indiranagar': 16500, 'Koramangala': 16000, 'HSR Layout': 12000, 'Jayanagar': 15500,
    'JP Nagar': 10000, 'BTM Layout': 10200, 'Whitefield': 8200, 'Marathahalli': 8500,
    'Bellandur': 9500, 'Sarjapur Road': 8000, 'Hebbal': 9800, 'Yelahanka': 7200,
    'Malleshwaram': 15500, 'Rajajinagar': 12500, 'Basaveshwaranagar': 10500, 'Vijayanagar': 11000,
    'Nagarbhavi': 8800, 'Basavanagudi': 14500, 'Bengaluru Average': 9300
}

def get_area_baseline(area):
    """
    Returns deterministic price baseline per sqft for a main area.
    """
    if area in FAMOUS_AREA_BASELINES:
        return FAMOUS_AREA_BASELINES[area]
    h = int(hashlib.md5(area.encode('utf-8')).hexdigest(), 16)
    return 4000 + (h % 11000) # Price range between 4,000 and 15,000 Rs/sqft

def get_sub_area_multiplier(sub_area):
    """
    Returns a deterministic price multiplier for specific sub-area designations.
    """
    if sub_area == 'Average':
        return 1.0
        
    specific_multipliers = {
        '1st Block': 1.10, '2nd Block': 1.05, '3rd Block': 1.15, '4th Block': 1.20,
        '5th Block': 1.10, '6th Block': 1.05, '7th Block': 1.10, '8th Block': 1.00, '9th Block': 0.95,
        'Sector 1': 0.95, 'Sector 2': 1.00, 'Sector 3': 1.02, 'Sector 4': 0.98,
        'Sector 5': 0.97, 'Sector 6': 0.96, 'Sector 7': 1.05,
        'Phase 1': 1.05, 'Phase 2': 1.00, 'Phase 3': 0.98, 'Phase 4': 0.95,
        'Phase 5': 0.90, 'Phase 6': 1.10, 'Phase 7': 0.88, 'Phase 8': 0.82, 'Phase 9': 0.78,
        '1st Stage': 0.95, '2nd Stage': 1.05, '3rd Stage': 0.92, '4th Stage': 0.90, '5th Stage': 0.88, '6th Stage': 0.85,
        'Hope Farm': 0.90, 'ECC Road': 1.07, 'Borewell Road': 1.00, 'Nallurhalli': 0.90, 'Hagadur': 0.82, 'Immadihalli': 0.80,
        'Double Road': 1.10, '100 Feet Road': 1.25, 'HAL 2nd Stage': 1.15,
        'Kempu Nagar': 0.92, 'Madiwala': 0.86, 'Udupi Garden': 1.02,
        'Kempapura': 0.94, 'Hebbal Valley': 0.88, 'Coffee Board Layout': 1.05, 'Amruthahalli': 0.85,
        'New Town': 1.04, 'Old Town': 0.94, 'Satellite Town': 0.90, 'Kogilu': 0.88, 'Attur': 0.80,
        '18th Cross': 1.08, '15th Cross': 1.05, 'Margosa Road': 1.12, 'Sampige Road': 1.10,
        'Industrial Town': 0.85, 'Extension': 0.90, 'Main Road': 1.08, 'Layout': 0.98,
        'Block A': 1.02, 'Block B': 1.00, 'Block C': 0.96,
        'Green Glen Layout': 1.02, 'Inner Ring Road': 1.15,
        '1st Cross': 0.98, '2nd Cross': 0.95
    }
    
    if sub_area in specific_multipliers:
        return specific_multipliers[sub_area]
        
    for key, val in specific_multipliers.items():
        if sub_area.endswith(key):
            return val
            
    # Deterministic fallback multiplier between 0.85 and 1.15
    h = int(hashlib.md5(sub_area.encode('utf-8')).hexdigest(), 16)
    return 0.85 + (h % 31) / 100.0

# ==========================================
# STEP 2: DATASET GENERATION
# ==========================================
def generate_dataset(filepath):
    """
    Generates a realistic hierarchical housing dataset for Bengaluru and saves it as dataset.csv.
    Guarantees that every single (area, sub_area) combination has at least some records
    so that the One-Hot Encoder handles all categories correctly.
    """
    print(f"[*] Generating realistic house price dataset at: {filepath}")
    np.random.seed(42)  # For reproducible results
    
    data = []
    
    # Phase A: Seed the dataset to ensure OHE has 100% complete coverage for all categories
    for area in MAIN_AREAS:
        sub_areas = get_sub_areas_for_area(area)
        base_rate = get_area_baseline(area)
        
        for sub_area in sub_areas:
            sub_mult = get_sub_area_multiplier(sub_area)
            effective_rate = base_rate * sub_mult
            
            # Generate 3 deterministic seed records per combination
            for bhk in [2, 3, 4]:
                if bhk == 2:
                    sqft = np.random.randint(900, 1350)
                    bath = 2
                    prop_type = np.random.choice(['Apartment', 'Independent House', 'Villa', 'Commercial Property'], p=[0.75, 0.15, 0.05, 0.05])
                elif bhk == 3:
                    sqft = np.random.randint(1400, 2000)
                    bath = 3
                    prop_type = np.random.choice(['Apartment', 'Independent House', 'Villa', 'Commercial Property'], p=[0.60, 0.20, 0.15, 0.05])
                else:  # 4 BHK
                    sqft = np.random.randint(2100, 3200)
                    bath = 4
                    prop_type = np.random.choice(['Villa', 'Independent House', 'Apartment', 'Commercial Property'], p=[0.50, 0.35, 0.10, 0.05])
                    
                type_multipliers = {
                    'Apartment': 1.0,
                    'Villa': 1.35,
                    'Independent House': 1.15,
                    'Commercial Property': 1.45
                }
                type_mult = type_multipliers[prop_type]
                
                price_in_rs = sqft * effective_rate * type_mult
                premium_in_rs = (bhk * 500000) + (bath * 300000)
                total_price_in_rs = price_in_rs + premium_in_rs
                price_lakhs = total_price_in_rs / 100000.0
                
                # Add standard noise
                noise = np.random.normal(0, price_lakhs * 0.04)
                price_lakhs = round(price_lakhs + noise, 2)
                price_lakhs = max(15.0, price_lakhs)
                
                data.append([area, sub_area, prop_type, sqft, bath, bhk, price_lakhs])
                
    seed_count = len(data)
    print(f"[+] Seeded {seed_count} rows ensuring 100% category coverage.")
    
    # Phase B: Generate random records to build up to 25,000 total rows
    while len(data) < 25000:
        area = np.random.choice(MAIN_AREAS)
        sub_areas = get_sub_areas_for_area(area)
        sub_area = np.random.choice(sub_areas)
        
        base_rate = get_area_baseline(area)
        sub_mult = get_sub_area_multiplier(sub_area)
        effective_rate = base_rate * sub_mult
        
        # Determine BHK and bathrooms
        bhk = int(np.random.choice([1, 2, 3, 4, 5], p=[0.10, 0.40, 0.35, 0.10, 0.05]))
        if bhk == 1:
            sqft = np.random.randint(500, 850)
            bath = 1
            prop_type = np.random.choice(['Apartment', 'Independent House'], p=[0.85, 0.15])
        elif bhk == 2:
            sqft = np.random.randint(900, 1350)
            bath = np.random.choice([1, 2], p=[0.15, 0.85])
            prop_type = np.random.choice(['Apartment', 'Independent House', 'Villa', 'Commercial Property'], p=[0.75, 0.15, 0.05, 0.05])
        elif bhk == 3:
            sqft = np.random.randint(1400, 2000)
            bath = np.random.choice([2, 3], p=[0.25, 0.75])
            prop_type = np.random.choice(['Apartment', 'Independent House', 'Villa', 'Commercial Property'], p=[0.60, 0.20, 0.15, 0.05])
        elif bhk == 4:
            sqft = np.random.randint(2100, 3200)
            bath = np.random.choice([3, 4, 5], p=[0.15, 0.75, 0.10])
            prop_type = np.random.choice(['Villa', 'Independent House', 'Apartment', 'Commercial Property'], p=[0.50, 0.35, 0.10, 0.05])
        else:  # 5 BHK
            sqft = np.random.randint(3300, 4800)
            bath = np.random.choice([4, 5], p=[0.35, 0.65])
            prop_type = np.random.choice(['Villa', 'Independent House', 'Apartment', 'Commercial Property'], p=[0.60, 0.30, 0.05, 0.05])
            
        type_multipliers = {
            'Apartment': 1.0,
            'Villa': 1.35,
            'Independent House': 1.15,
            'Commercial Property': 1.45
        }
        type_mult = type_multipliers[prop_type]
        
        price_in_rs = sqft * effective_rate * type_mult
        premium_in_rs = (bhk * 500000) + (bath * 300000)
        total_price_in_rs = price_in_rs + premium_in_rs
        price_lakhs = total_price_in_rs / 100000.0
        
        noise = np.random.normal(0, price_lakhs * 0.08)
        price_lakhs = round(price_lakhs + noise, 2)
        price_lakhs = max(15.0, price_lakhs)
        
        data.append([area, sub_area, prop_type, sqft, bath, bhk, price_lakhs])
        
    df = pd.DataFrame(data, columns=['area', 'sub_area', 'property_type', 'total_sqft', 'bath', 'bhk', 'price'])
    # Remove duplicates if any were generated
    df.drop_duplicates(inplace=True)
    df.to_csv(filepath, index=False)
    print(f"[+] Dataset saved to {filepath} successfully with {len(df)} records!")

# ==========================================
# STEP 3: ML FEATURE IMPORTANCE GENERATION
# ==========================================
def generate_feature_importance_chart(rf_pipeline, static_dir):
    """
    Computes feature importances from the Random Forest model,
    groups them by structural categories, and plots a horizontal bar chart.
    """
    print("[*] Generating Grouped Feature Importance chart using Random Forest...")
    rf_model = rf_pipeline.named_steps['regressor']
    preprocessor = rf_pipeline.named_steps['preprocessor']
    
    feature_names = preprocessor.get_feature_names_out()
    importances = rf_model.feature_importances_
    
    importance_map = {
        'Area (sqft)': 0.0,
        'Main Area': 0.0,
        'Sub-Area': 0.0,
        'Property Type': 0.0,
        'Bedrooms (BHK)': 0.0,
        'Bathrooms': 0.0
    }
    
    for name, imp in zip(feature_names, importances):
        if 'total_sqft' in name:
            importance_map['Area (sqft)'] += imp
        elif 'bhk' in name:
            importance_map['Bedrooms (BHK)'] += imp
        elif 'bath' in name:
            importance_map['Bathrooms'] += imp
        elif 'property_type' in name:
            importance_map['Property Type'] += imp
        elif 'sub_area' in name:
            importance_map['Sub-Area'] += imp
        elif 'area' in name:
            importance_map['Main Area'] += imp
            
    # Normalize to 100%
    total = sum(importance_map.values())
    if total > 0:
        for k in importance_map:
            importance_map[k] = (importance_map[k] / total) * 100
            
    features = list(importance_map.keys())
    values = list(importance_map.values())
    
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor('none')
    ax.set_facecolor('none')
    
    colors = ['#6366f1', '#8b5cf6', '#a78bfa', '#c084fc', '#e879f9', '#f472b6']
    bars = ax.barh(features, values, color=colors, edgecolor='none', height=0.45)
    
    # Annotate percentage numbers
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 1.5, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', 
                va='center', ha='left', color='#f3f4f6', fontweight='bold', fontsize=9)
                
    ax.set_xlabel('Importance Percentage (%)', color='#9ca3af', fontsize=10, labelpad=8)
    ax.set_title('Grouped Feature Importance Analysis (Random Forest)', color='#f3f4f6', fontsize=12, pad=12, fontweight='bold')
    
    ax.set_xlim(0, 105)
    ax.invert_yaxis()
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color((1, 1, 1, 0.15))
    ax.spines['bottom'].set_color((1, 1, 1, 0.15))
    ax.tick_params(colors='#f3f4f6', labelsize=9)
    
    plt.tight_layout()
    chart_path = os.path.join(static_dir, 'feature_importance.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight', transparent=True)
    plt.close()
    print(f"[+] Feature importance chart saved to: {chart_path}")

# ==========================================
# STEP 4: MODEL TRAINING
# ==========================================
def train_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, 'dataset.csv')
    model_path = os.path.join(current_dir, 'model.pkl')
    
    # 1. Regenerate dataset
    generate_dataset(dataset_path)
    
    # 2. Load the dataset
    df = pd.read_csv(dataset_path)
    print("\n--- Dataset Preview ---")
    print(df.head())
    print(f"Total Rows: {len(df)}")
    print("-----------------------\n")
    
    # 3. Separate features (X) and label (y)
    X = df[['area', 'sub_area', 'property_type', 'total_sqft', 'bath', 'bhk']]
    y = df['price']
    
    # 4. Split dataset into Training (80%) and Testing (20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"[*] Training sample size: {X_train.shape[0]}")
    print(f"[*] Testing sample size: {X_test.shape[0]}")
    
    # 5. Preprocessing Setup: OneHotEncoder for Categorical Columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['area', 'sub_area', 'property_type']),
            ('num', 'passthrough', ['total_sqft', 'bath', 'bhk'])
        ]
    )
    
    # 6. Train the 3 pipelines
    # LR Pipeline
    pipeline_lr = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    print("[*] Training Linear Regression pipeline...")
    pipeline_lr.fit(X_train, y_train)
    
    # DT Pipeline
    pipeline_dt = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', DecisionTreeRegressor(max_depth=14, random_state=42))
    ])
    print("[*] Training Decision Tree Regressor pipeline...")
    pipeline_dt.fit(X_train, y_train)
    
    # RF Pipeline
    pipeline_rf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, max_depth=14, random_state=42, n_jobs=-1))
    ])
    print("[*] Training Random Forest Regressor pipeline...")
    pipeline_rf.fit(X_train, y_train)
    print("[+] Model pipelines training complete!")
    
    # 7. Evaluate Performance
    models = {
        'lr': pipeline_lr,
        'dt': pipeline_dt,
        'rf': pipeline_rf
    }
    
    metrics_dict = {}
    for name, pipeline in models.items():
        preds = pipeline.predict(X_test)
        r2 = metrics.r2_score(y_test, preds)
        mae = metrics.mean_absolute_error(y_test, preds)
        rmse = np.sqrt(metrics.mean_squared_error(y_test, preds))
        
        metrics_dict[name] = {
            'r2': round(float(r2), 4),
            'mae': round(float(mae), 2),
            'rmse': round(float(rmse), 2)
        }
        
    best_model = max(metrics_dict.keys(), key=lambda k: metrics_dict[k]['r2'])
    
    print("\n--- Model Performance Comparison ---")
    for name, m in metrics_dict.items():
        print(f"Model: {name.upper()}")
        print(f"  R^2 (Accuracy) : {m['r2']:.4f} ({m['r2']*100:.2f}%)")
        print(f"  MAE            : {m['mae']:.2f} Lakhs")
        print(f"  RMSE           : {m['rmse']:.2f} Lakhs")
    print(f"Best Model Selected: {best_model.upper()}")
    print("------------------------------------\n")
    
    # 8. Generate feature importance chart
    static_dir = os.path.join(current_dir, 'static')
    if not os.path.exists(static_dir):
        os.makedirs(static_dir)
    generate_feature_importance_chart(pipeline_rf, static_dir)
    
    # 9. Package models and metrics and save as model.pkl
    model_data = {
        'lr': pipeline_lr,
        'dt': pipeline_dt,
        'rf': pipeline_rf,
        'metrics': metrics_dict,
        'best_model': best_model
    }
    
    print(f"[*] Saving trained model pipelines to: {model_path}")
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    print("[+] Models successfully saved as model.pkl!")

if __name__ == '__main__':
    train_model()
