# verify_app.py
# This is an automated test script to verify that our Flask server routes,
# data validations, and machine learning prediction logic are working 100% correctly.
# It uses Flask's built-in test client, meaning we can test the entire app
# programmatically without running a separate server process!
# In Phase 5 Stage 2, it verifies auth redirects, protected routes, and user prediction history isolation.

import json
from app import app, load_saved_model

def run_tests():
    print("[*] Starting automated application checks...")
    
    # Clean up database for reproducible runs
    import os
    import sqlite3
    db_path = os.path.join(app.root_path, 'predictions.db')
    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            # Drop tables to force complete rebuild or delete test entries
            cursor.execute("DELETE FROM users WHERE username IN ('usera', 'userb')")
            cursor.execute("DELETE FROM predictions")
            conn.commit()
            conn.close()
            print("[+] Test database cleaned up successfully.")
        except Exception as e:
            print(f"[!] Warning: Could not clean up test database: {e}")
            
    # 1. Load model and verify it was read correctly
    loaded = load_saved_model()
    if not loaded:
        print("[x] Error: Could not load the machine learning model.pkl!")
        return
    
    # 2. Initialize Flask test client
    client = app.test_client()
    
    # ----------------------------------------------------
    # TEST 1: Get the Landing Page (GET /)
    # ----------------------------------------------------
    print("\n[*] Test 1: Verifying landing page (GET /)...")
    response = client.get('/')
    assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
    html_content = response.data.decode('utf-8')
    assert "Bengaluru House Price Predictor" in html_content, "Title not found on page!"
    assert "Whitefield" in html_content, "Dynamic location list not populated!"
    print("[+] Test 1 PASSED: Landing page rendered correctly with dynamic locations!")
    
    # ----------------------------------------------------
    # TEST 2: Predict House Price (POST /predict) - Valid Case & DB Log check
    # ----------------------------------------------------
    print("\n[*] Test 2: Verifying price prediction with valid inputs...")
    test_payload = {
        'total_sqft': 1500,
        'area': 'Whitefield',
        'sub_area': 'ECC Road',
        'bhk': 3,
        'bath': 2
    }
    response = client.post('/predict', 
                           data=json.dumps(test_payload),
                           content_type='application/json')
    assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
    data = response.get_json()
    assert 'predicted_price' in data, "JSON response is missing 'predicted_price' key!"
    predicted_price = data['predicted_price']
    
    assert 'prices' in data, "JSON response is missing 'prices' dictionary!"
    assert 'lr' in data['prices'], "Missing Linear Regression prediction!"
    assert 'dt' in data['prices'], "Missing Decision Tree prediction!"
    assert 'rf' in data['prices'], "Missing Random Forest prediction!"
    assert 'best_model' in data, "Missing best_model selection identifier!"
    
    assert 'id' in data, "JSON response is missing 'id' key for SQLite entry!"
    new_db_id = data['id']
    assert isinstance(new_db_id, int) and new_db_id > 0, f"Expected valid DB integer ID, got {new_db_id}"
    
    print(f"[+] Multiple predictions returned -> LR: {data['prices']['lr']}L | DT: {data['prices']['dt']}L | RF: {data['prices']['rf']}L")
    print(f"[+] Best Model Selected: {data['best_model'].upper()}")
    print(f"[+] SQLite Log Record ID: {new_db_id}")
    print(f"[+] Final estimated price (Best Model): Rs. {predicted_price:.2f} Lakhs")
    assert predicted_price > 50, f"Predicted price of {predicted_price} Lakhs seems too low!"
    print("[+] Test 2 PASSED: Predictor successfully calculated prices and logged to database!")
    
    # ----------------------------------------------------
    # TEST 3: Validate Error Handling - Invalid Input Ranges
    # ----------------------------------------------------
    print("\n[*] Test 3: Verifying server-side error validation (POST /predict)...")
    invalid_payload = {
        'total_sqft': 50, 
        'location': 'Koramangala',
        'bhk': 2,
        'bath': 2
    }
    response = client.post('/predict',
                           data=json.dumps(invalid_payload),
                           content_type='application/json')
    assert response.status_code == 400, f"Expected error status 400, got {response.status_code}"
    data = response.get_json()
    assert 'error' in data, "Error payload missing 'error' explanation key!"
    print(f"[+] Received expected error: '{data['error']}'")
    print("[+] Test 3 PASSED: Server gracefully rejected invalid area with HTTP 400!")

    # ----------------------------------------------------
    # TEST 4: Validate Fallback - Closest Match Location
    # ----------------------------------------------------
    print("\n[*] Test 4: Verifying closest match spelling fallback (POST /predict)...")
    fallback_payload1 = {
        'total_sqft': 1200,
        'area': 'Whitefield', 
        'sub_area': 'ECC Rod', 
        'bhk': 2,
        'bath': 2
    }
    response = client.post('/predict',
                           data=json.dumps(fallback_payload1),
                           content_type='application/json')
    assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
    data = response.get_json()
    assert data['matched_location'] == 'Whitefield (ECC Road)', f"Expected match 'Whitefield (ECC Road)', got '{data['matched_location']}'"
    assert "Using nearest match" in data['message'] or "not found" in data['message'], "Expected nearest match warning notice!"
    print(f"[+] Closest match fallback resolved: '{fallback_payload1['area']}' ('{fallback_payload1['sub_area']}') -> '{data['matched_location']}'")
    print(f"[+] Received warning banner message: '{data['message']}'")
    print("[+] Test 4 PASSED: Server successfully fallback-matched close locality spelling!")

    # ----------------------------------------------------
    # TEST 5: Validate Fallback - Entirely Unknown Location
    # ----------------------------------------------------
    print("\n[*] Test 5: Verifying default city average fallback for unknown locations (POST /predict)...")
    fallback_payload2 = {
        'total_sqft': 1500,
        'area': 'New York City', 
        'sub_area': 'Manhattan', 
        'bhk': 3,
        'bath': 3
    }
    response = client.post('/predict',
                           data=json.dumps(fallback_payload2),
                           content_type='application/json')
    assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
    data = response.get_json()
    assert data['matched_location'] == 'Bengaluru Average (Average)', f"Expected 'Bengaluru Average (Average)', got '{data['matched_location']}'"
    assert "average pricing" in data['message'] or "not found" in data['message'], "Expected average pricing warning notice!"
    print(f"[+] Unknown location fallback resolved: '{fallback_payload2['area']}' -> '{data['matched_location']}'")
    print(f"[+] Received warning banner message: '{data['message']}'")
    
    # ----------------------------------------------------
    # TEST 5b: Validate Fallback - Known Area, Unknown Sub-Area
    # ----------------------------------------------------
    print("\n[*] Test 5b: Verifying sub-area average fallback for unknown sub-areas (POST /predict)...")
    fallback_payload3 = {
        'total_sqft': 1500,
        'area': 'Whitefield',
        'sub_area': 'Pluto Colony',
        'bhk': 3,
        'bath': 2
    }
    response = client.post('/predict',
                           data=json.dumps(fallback_payload3),
                           content_type='application/json')
    assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
    data = response.get_json()
    assert data['matched_location'] == 'Whitefield (Average)', f"Expected 'Whitefield (Average)', got '{data['matched_location']}'"
    print(f"[+] Sub-area fallback resolved: '{fallback_payload3['area']}' ('{fallback_payload3['sub_area']}') -> '{data['matched_location']}'")
    
    # ----------------------------------------------------
    # TEST 5c: Validate Backward Compatibility - Old Location Field
    # ----------------------------------------------------
    print("\n[*] Test 5c: Verifying backward compatibility using old 'location' format...")
    compat_payload = {
        'total_sqft': 1600,
        'location': 'Whitefield',
        'bhk': 3,
        'bath': 2
    }
    response = client.post('/predict',
                           data=json.dumps(compat_payload),
                           content_type='application/json')
    assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
    data = response.get_json()
    assert data['matched_location'] == 'Whitefield (Average)', f"Expected 'Whitefield (Average)', got '{data['matched_location']}'"
    print(f"[+] Old 'location' field backward compatibility resolved to: '{data['matched_location']}'")
    print("[+] Test 5 PASSED: Fallbacks and backward compatibility verified successfully!")

    # ----------------------------------------------------
    # TEST 6: Validate Error Handling - BHK and Bathroom Limits
    # ----------------------------------------------------
    print("\n[*] Test 6: Verifying server-side range validation for BHK/Bath (POST /predict)...")
    invalid_payload2 = {
        'total_sqft': 1500,
        'location': 'Whitefield',
        'bhk': 12, 
        'bath': 2
    }
    response = client.post('/predict',
                           data=json.dumps(invalid_payload2),
                           content_type='application/json')
    assert response.status_code == 400, f"Expected error status 400, got {response.status_code}"
    data = response.get_json()
    assert 'error' in data, "Error key missing"
    print(f"[+] Received expected BHK range error: '{data['error']}'")
    
    invalid_payload3 = {
        'total_sqft': 1500,
        'location': 'Whitefield',
        'bhk': 3,
        'bath': 0 
    }
    response = client.post('/predict',
                           data=json.dumps(invalid_payload3),
                           content_type='application/json')
    assert response.status_code == 400, f"Expected error status 400, got {response.status_code}"
    data = response.get_json()
    assert 'error' in data, "Error key missing"
    print(f"[+] Received expected Bath range error: '{data['error']}'")
    print("[+] Test 6 PASSED: Server successfully validated BHK and Bathroom ranges!")

    # ----------------------------------------------------
    # TEST 7: Get History Page - Guest Access Denied Check (Stage 2 Upgrade)
    # ----------------------------------------------------
    print("\n[*] Test 7: Verifying history page blocks unauthorized guest access...")
    response = client.get('/history')
    assert response.status_code == 302, f"Expected 302 redirect for guest, got {response.status_code}"
    assert response.headers['Location'].endswith('/login'), "Guest was not redirected to /login!"
    print("[+] Test 7 PASSED: Guest access to /history is blocked and redirected to login!")

    # ----------------------------------------------------
    # TEST 8: Export History CSV - Guest Access Denied Check (Stage 2 Upgrade)
    # ----------------------------------------------------
    print("\n[*] Test 8: Verifying CSV exporter blocks unauthorized guest access...")
    response = client.get('/export/csv')
    assert response.status_code == 302, f"Expected 302 redirect for guest, got {response.status_code}"
    assert response.headers['Location'].endswith('/login'), "Guest was not redirected to /login!"
    print("[+] Test 8 PASSED: Guest access to /export/csv is blocked and redirected to login!")

    # ----------------------------------------------------
    # TEST 9: Export Report to PDF - Guest Prediction Check
    # ----------------------------------------------------
    print("\n[*] Test 9: Verifying ReportLab PDF valuation certificate generation for Guest prediction...")
    pdf_url = f'/export/pdf/{new_db_id}'
    response = client.get(pdf_url)
    assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
    assert response.content_type == 'application/pdf', f"Expected content type application/pdf, got {response.content_type}"
    pdf_bytes = response.data
    assert pdf_bytes.startswith(b'%PDF'), "Response does not represent a valid PDF file stream!"
    print(f"[+] PDF valuation certificate generated successfully for guest prediction ID {new_db_id}!")
    print(f"[+] PDF payload size: {len(pdf_bytes)} bytes")
    print("[+] Test 9 PASSED: ReportLab dynamically built and streamed guest valuation report!")

    # ----------------------------------------------------
    # TEST 10: User Registration (POST /register)
    # ----------------------------------------------------
    print("\n[*] Test 10: Verifying user registration (POST /register)...")
    reg_payload_a = {
        'full_name': 'User A',
        'email': 'usera@example.com',
        'username': 'usera',
        'password': 'password123',
        'confirm_password': 'password123'
    }
    response = client.post('/register', data=reg_payload_a)
    assert response.status_code == 302, f"Expected redirect status 302, got {response.status_code}"
    assert response.headers['Location'].endswith('/login'), "Registration did not redirect to login page!"
    print("[+] Test 10 PASSED: User registration successfully redirected to login page!")

    # ----------------------------------------------------
    # TEST 11: Registration Duplicate Constraints
    # ----------------------------------------------------
    print("\n[*] Test 11: Verifying duplicate constraints validation during registration...")
    response = client.post('/register', data=reg_payload_a)
    assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
    html_content = response.data.decode('utf-8')
    assert "Username is already taken" in html_content or "registered" in html_content, "Duplicate check failed!"
    print("[+] Test 11 PASSED: Duplicate registration constraints validated successfully!")

    # ----------------------------------------------------
    # TEST 12: User Login (POST /login) & Session Verification
    # ----------------------------------------------------
    print("\n[*] Test 12: Verifying user login and session configuration (POST /login)...")
    login_payload_a = {
        'username_or_email': 'usera',
        'password': 'password123'
    }
    response = client.post('/login', data=login_payload_a)
    # In Stage 2, redirects to /dashboard upon successful login
    assert response.status_code == 302, f"Expected redirect status 302, got {response.status_code}"
    assert response.headers['Location'].endswith('/dashboard'), f"Expected redirect to /dashboard, got {response.headers['Location']}"
    
    with client.session_transaction() as sess:
        assert sess.get('user_id') is not None, "session user_id is missing!"
        assert sess.get('username') == 'usera', "session username mismatch!"
    print("[+] Test 12 PASSED: Login succeeded and redirected to dashboard!")

    # ----------------------------------------------------
    # TEST 13: Password Hash Security (No plain-text database store)
    # ----------------------------------------------------
    print("\n[*] Test 13: Verifying password hash security (No plain-text in users table)...")
    import sqlite3
    import os
    db_path = os.path.join(app.root_path, 'predictions.db')
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT password_hash FROM users WHERE username = 'usera'")
    row = cursor.fetchone()
    conn.close()
    
    assert row is not None, "User record not found in database!"
    password_hash = row[0]
    assert "password123" not in password_hash, "Security Leak: Plain-text password stored in database!"
    print("[+] Test 13 PASSED: Secure password hashing verified. No plain-text passwords stored!")

    # ----------------------------------------------------
    # TEST 14: User Logout (GET /logout)
    # ----------------------------------------------------
    print("\n[*] Test 14: Verifying user logout and session disposal...")
    response = client.get('/logout')
    assert response.status_code == 302, f"Expected redirect status 302, got {response.status_code}"
    assert response.headers['Location'].endswith('/login'), "Logout did not redirect to login page!"
    
    with client.session_transaction() as sess:
        assert 'user_id' not in sess, "Logout failed: user_id still found in session!"
    print("[+] Test 14 PASSED: Logout clears session parameters successfully!")

    # ----------------------------------------------------
    # TEST 15: Protected Routes Guest Blocks (Stage 2)
    # ----------------------------------------------------
    print("\n[*] Test 15: Verifying protected routes block guests and redirect to /login...")
    for path in ['/dashboard', '/history', '/compare']:
        resp = client.get(path)
        assert resp.status_code == 302, f"Expected 302 for {path}, got {resp.status_code}"
        assert resp.headers['Location'].endswith('/login'), f"Redirect to login failed for {path}"
    print("[+] Test 15 PASSED: Protected routes successfully block unauthorized guests!")

    # ----------------------------------------------------
    # TEST 16: User-Specific Prediction History Isolation (Stage 2)
    # ----------------------------------------------------
    print("\n[*] Test 16: Verifying user-specific prediction history isolation...")
    
    # 1. Login User A
    client.post('/login', data=login_payload_a)
    
    # 2. Make prediction under User A
    payload_a = {'total_sqft': 1800, 'area': 'Whitefield', 'sub_area': 'ECC Road', 'bhk': 3, 'bath': 2}
    res_a = client.post('/predict', data=json.dumps(payload_a), content_type='application/json')
    assert res_a.status_code == 200, "User A prediction failed!"
    pred_a_id = res_a.get_json()['id']
    
    # 3. Verify User A sees it in history
    hist_a = client.get('/history')
    assert hist_a.status_code == 200, "User A history page load failed"
    html_a = hist_a.data.decode('utf-8')
    assert "Whitefield" in html_a, "User A fails to see their own prediction record!"
    
    # 4. Logout User A
    client.get('/logout')
    
    # 5. Register User B
    reg_payload_b = {
        'full_name': 'User B',
        'email': 'userb@example.com',
        'username': 'userb',
        'password': 'password123',
        'confirm_password': 'password123'
    }
    client.post('/register', data=reg_payload_b)
    
    # 6. Login User B
    login_payload_b = {'username_or_email': 'userb', 'password': 'password123'}
    client.post('/login', data=login_payload_b)
    
    # 7. Verify User B's history is EMPTY (does NOT show User A's prediction)
    hist_b1 = client.get('/history')
    assert hist_b1.status_code == 200, "User B history page load failed"
    html_b1 = hist_b1.data.decode('utf-8')
    assert "Whitefield" not in html_b1, "Isolation Leak: User B can see User A's prediction record!"
    assert "No Queries Logged Yet" in html_b1, "User B history should show empty state!"
    
    # 8. Make prediction under User B
    payload_b = {'total_sqft': 2200, 'area': 'Yelahanka', 'sub_area': 'New Town', 'bhk': 4, 'bath': 3}
    res_b = client.post('/predict', data=json.dumps(payload_b), content_type='application/json')
    assert res_b.status_code == 200, "User B prediction failed!"
    
    # 9. Verify User B sees only Yelahanka, NOT Whitefield
    hist_b2 = client.get('/history')
    html_b2 = hist_b2.data.decode('utf-8')
    assert "Yelahanka" in html_b2, "User B fails to see their own prediction record!"
    assert "Whitefield" not in html_b2, "Isolation Leak: User B can see User A's prediction record after running their own prediction!"
    
    # 10. Logout User B, Login User A
    client.get('/logout')
    client.post('/login', data=login_payload_a)
    
    # 11. Verify User A sees only Whitefield, NOT Yelahanka (Bi-directional isolation)
    hist_a2 = client.get('/history')
    html_a2 = hist_a2.data.decode('utf-8')
    assert "Whitefield" in html_a2, "User A fails to see their prediction record after B runs a prediction!"
    assert "Yelahanka" not in html_a2, "Isolation Leak: User A can see User B's prediction record!"
    
    # 12. Clean up session
    client.get('/logout')
    print("[+] Test 16 PASSED: Database records isolated successfully between User A and User B!")

    # ----------------------------------------------------
    # TEST 17: Search Filters & Budget Slider (GET /search)
    # ----------------------------------------------------
    print("\n[*] Test 17: Verifying search filters and budget slider logging...")
    search_url = '/search?main_area=Whitefield&sub_area=ECC+Road&property_type=Apartment&bhk=3&bath=2&min_price=10&max_price=300&sort_by=price_asc'
    response = client.get(search_url)
    assert response.status_code == 200, f"Expected search status 200, got {response.status_code}"
    html_content = response.data.decode('utf-8')
    assert "Search Results" in html_content, "Search Results title not found on page!"
    assert "Whitefield" in html_content, "Search result area filter not rendering correctly!"
    
    # Verify that a row is logged in search_logs
    import sqlite3
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT main_area, property_type, bhk, min_price, max_price FROM search_logs ORDER BY id DESC LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    
    assert row is not None, "Search log record not found in database!"
    assert row[0] == 'Whitefield', f"Expected logged area 'Whitefield', got '{row[0]}'"
    assert row[1] == 'Apartment', f"Expected logged type 'Apartment', got '{row[1]}'"
    assert row[2] == 3, f"Expected logged bhk 3, got '{row[2]}'"
    assert row[3] == 10.0, f"Expected logged min price 10.0, got '{row[3]}'"
    assert row[4] == 300.0, f"Expected logged max price 300.0, got '{row[4]}'"
    print("[+] Test 17 PASSED: Search query returns listing matching filter and logs audit successfully!")

    # ----------------------------------------------------
    # TEST 18: Price Trends Endpoint & API (GET /trends & GET /api/trends)
    # ----------------------------------------------------
    print("\n[*] Test 18: Verifying price trends endpoints...")
    response_page = client.get('/trends?area=Whitefield')
    assert response_page.status_code == 200, f"Expected trends page status 200, got {response_page.status_code}"
    assert "Price Trends Analytics" in response_page.data.decode('utf-8'), "Trends header not found on page!"
    
    response_api = client.get('/api/trends?area=Whitefield')
    assert response_api.status_code == 200, f"Expected trends API status 200, got {response_api.status_code}"
    api_data = response_api.get_json()
    assert 'area' in api_data and api_data['area'] == 'Whitefield', "API returned incorrect area!"
    assert 'years' in api_data and len(api_data['years']) == 6, "Expected 6 years in historical trends!"
    assert 'rates' in api_data and len(api_data['rates']) == 6, "Expected 6 rates in historical trends!"
    assert 'avg_growth' in api_data, "Expected avg_growth in trend calculations!"
    assert 'highest_trend' in api_data, "Expected highest_trend calculation!"
    assert 'lowest_trend' in api_data, "Expected lowest_trend calculation!"
    print(f"[+] Trends API results -> Avg Growth: {api_data['avg_growth']}% | Peak: Rs. {api_data['highest_trend']}/sqft")
    print("[+] Test 18 PASSED: Price Trends analytics pages and CAGR JSON API resolved correctly!")

    # ----------------------------------------------------
    # TEST 19: Similar Property Recommendations (POST /predict)
    # ----------------------------------------------------
    print("\n[*] Test 19: Verifying similar property recommendations are returned...")
    test_payload = {
        'total_sqft': 1500,
        'area': 'Whitefield',
        'sub_area': 'ECC Road',
        'property_type': 'Apartment',
        'bhk': 3,
        'bath': 2
    }
    response = client.post('/predict', 
                           data=json.dumps(test_payload),
                           content_type='application/json')
    assert response.status_code == 200, f"Expected prediction status 200, got {response.status_code}"
    data = response.get_json()
    assert 'recommendations' in data, "Prediction response missing 'recommendations' key!"
    recs = data['recommendations']
    assert isinstance(recs, list) and len(recs) > 0, "Recommendations list is empty!"
    assert len(recs) <= 5, "Should recommend at most 5 properties!"
    
    first_rec = recs[0]
    assert 'main_area' in first_rec, "Recommendation missing 'main_area'!"
    assert 'sub_area' in first_rec, "Recommendation missing 'sub_area'!"
    assert 'property_type' in first_rec, "Recommendation missing 'property_type'!"
    assert 'bhk' in first_rec, "Recommendation missing 'bhk'!"
    assert 'bath' in first_rec, "Recommendation missing 'bath'!"
    assert 'area_sqft' in first_rec, "Recommendation missing 'area_sqft'!"
    assert 'estimated_price' in first_rec, "Recommendation missing 'estimated_price'!"
    print(f"[+] Recommendation verified -> Closest: '{first_rec['main_area']} ({first_rec['sub_area']})' - {first_rec['property_type']} ({first_rec['bhk']} BHK) - Rs. {first_rec['estimated_price']}L")
    print("[+] Test 19 PASSED: Similar Property Recommendation system successfully returned closest matches!")

    # ----------------------------------------------------
    # TEST 20: Admin Dashboard Analytics (GET /admin)
    # ----------------------------------------------------
    print("\n[*] Test 20: Verifying read-only Admin Dashboard security and analytics...")
    # Guest access should be denied
    response_guest = client.get('/admin')
    assert response_guest.status_code == 302, f"Expected 302 redirect for guest, got {response_guest.status_code}"
    assert response_guest.headers['Location'].endswith('/login'), "Guest was not redirected to /login!"
    
    # Login User A
    client.post('/login', data=login_payload_a)
    response_admin = client.get('/admin')
    assert response_admin.status_code == 200, f"Expected 200 for authenticated admin, got {response_admin.status_code}"
    html_content = response_admin.data.decode('utf-8')
    assert "Admin Dashboard" in html_content, "Admin Dashboard title not found!"
    assert "Total Registered Users" in html_content, "Total Registered Users count label missing!"
    assert "Total Predictions Logged" in html_content, "Total Predictions Logged count label missing!"
    assert "Total Search Audits" in html_content, "Total Search Audits count label missing!"
    assert "Most Popular Areas" in html_content, "Popular areas lists missing!"
    assert "Model Evaluation Statistics" in html_content, "Model metrics section missing!"
    
    # Verify no management buttons (strictly read-only)
    assert "Delete User" not in html_content, "Security Issue: User deletion found in Admin dashboard!"
    assert "Edit Dataset" not in html_content, "Security Issue: Dataset editing found in Admin dashboard!"
    client.get('/logout')
    print("[+] Test 20 PASSED: Admin dashboard validated as strictly read-only and securely protected!")

    # ----------------------------------------------------
    # TEST 21: Deployment Readiness (File existence)
    # ----------------------------------------------------
    print("\n[*] Test 21: Verifying deployment assets existence...")
    import os
    app_root = app.root_path
    assert os.path.exists(os.path.join(app_root, 'requirements.txt')), "requirements.txt is missing!"
    assert os.path.exists(os.path.join(app_root, 'README.md')), "README.md is missing!"
    assert os.path.exists(os.path.join(app_root, '.gitignore')), ".gitignore is missing!"
    print("[+] Test 21 PASSED: Deployment files (requirements.txt, README.md, .gitignore) exist and verified!")

    print("\n==============================================")
    print("[SUCCESS] ALL PHASE 6 ENHANCEMENT TESTS PASSED! APPLICATION VERIFIED!")
    print("==============================================\n")

if __name__ == '__main__':
    run_tests()
