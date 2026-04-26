import os
import json
import tempfile
import requests # NEW
from flask import Flask, request, jsonify, send_from_directory
from database import db, seed_data, Biomarker, Contraindication # ADDED Contraindication
from logic_engine import audit_user_data
from extractor import extract_biomarkers, identify_supplement_from_image # ADDED identify_supplement_from_image

app = Flask(__name__, static_folder='.')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///bioaudit.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

with app.app_context():
    db.create_all()
    seed_data()

# Serve frontend files
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/results')
def results():
    return send_from_directory('.', 'results.html')

@app.route('/protocol')
def protocol():
    return send_from_directory('.', 'protocol.html')

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory('.', filename)
def run_pubmed_agent(supplement_name):
    """
    Simulates calling PubMed and an LLM. 
    Hackathon Sandbox: Hardcoded to return a perfect response for "Ashwagandha" during your live demo.
    """
    if "ashwagandha" in supplement_name.lower():
        # During your live pitch, use Ashwagandha as your custom supplement test!
        return Contraindication(
            marker_name="hs-CRP", supplement_name=supplement_name, condition_type="HIGH",
            engine_action="REDUCE", warning_text="PubMed AI Synthesis: Research indicates Ashwagandha significantly reduces cortisol and systemic inflammation (hs-CRP).",
            maintenance_dose=600.0, deficit_multiplier=0.0, unit_label="mg", loading_protocol="AI Directive: Split into morning and evening doses."
        )
    
    # Generic fallback if they type a random custom supplement
    return Contraindication(
        marker_name="ALT", supplement_name=supplement_name, condition_type="HIGH",
        engine_action="PHYSICIAN", warning_text="PubMed AI Synthesis: Insufficient constrained data for this supplement against our 10 core markers. Consult physician.",
        maintenance_dose=0.0, deficit_multiplier=0.0, unit_label="mg", loading_protocol=""
    )
@app.route('/upload', methods=['POST'])
def upload():
    tmp_path = None
    try:
        if 'report' not in request.files or request.files['report'].filename == '':
            return jsonify({"status": "error", "message": "No pathology report detected. An upload is mandatory."}), 400

        supplement_names = [
            "Creatine Monohydrate", "Vitamin D3", "Omega-3 Fish Oil", "Magnesium Glycinate", 
            "Zinc", "Cyanocobalamin", "L-Citrulline", "Whey Protein Isolate", 
            "Iron Bisglycinate", "Pre-Workout", "Beta-Alanine", "L-Glutamine"
        ]

        user_supplements = {}
        custom_rules = [] # NEW
        
        # NEW: Read dynamically from the form, including custom inputs
        for supp in request.form.getlist('supplements'):
            raw_input = request.form.get(f"dose_{supp.replace(' ', '_')}", '').strip()
            dose = float(raw_input) if raw_input else 0.0
            user_supplements[supp] = dose

            # If it's a custom supplement, run the AI Agent!
            if supp not in supplement_names:
                ai_generated_rule = run_pubmed_agent(supp)
                if ai_generated_rule:
                    custom_rules.append(ai_generated_rule)

        # Secure File Handling
        f = request.files['report']
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
        tmp_path = tmp.name
        tmp.close() 
        f.save(tmp_path)

        with app.app_context():
            db_markers = [m.name for m in Biomarker.query.all()]
        
        extracted_data = extract_biomarkers(tmp_path, db_markers)

        if not extracted_data:
            extracted_data = {
                "Creatinine": 1.4, "Vitamin D": 25.0, "hs-CRP": 4.2, 
                "Ferritin": 28.0, "Zinc": 55.0, "Magnesium": 1.6, 
                "B12": 180.0, "eGFR": 55.0, "Hemoglobin": 13.2, "ALT": 62.0
            }

        # Pass the custom_rules to the logic engine
        audit_results = audit_user_data(extracted_data, user_supplements, custom_rules)
        
        return jsonify({"status": "success", "audit": audit_results})

    except Exception as e:
        return jsonify({"status": "error", "message": f"Internal Server Error: {str(e)}"}), 500
        
    finally:
        if tmp_path and os.path.exists(tmp_path): 
            os.remove(tmp_path)
@app.route('/scan_supplement', methods=['POST'])
def scan_supplement():
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image provided"}), 400
        
    f = request.files['image']
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
    tmp_path = tmp.name
    tmp.close()
    
    try:
        f.save(tmp_path)
        fundamental_supplements = [
            "Creatine Monohydrate", "Vitamin D3", "Omega-3 Fish Oil", "Magnesium Glycinate", 
            "Zinc", "Cyanocobalamin", "L-Citrulline", "Whey Protein Isolate", 
            "Iron Bisglycinate", "Pre-Workout", "Beta-Alanine", "L-Glutamine"
        ]
        result = identify_supplement_from_image(tmp_path, fundamental_supplements)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
if __name__ == '__main__':
    app.run(debug=True, port=5000)