import pdfplumber
import torch
import re
import cv2
import numpy as np
from sentence_transformers import SentenceTransformer, util
import pytesseract
from PIL import Image
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
# Load the NLP model globally so it only initializes once (saves processing time)
model = SentenceTransformer('all-MiniLM-L6-v2')

def extract_biomarkers(pdf_path: str, db_markers: list) -> dict:
    """
    Parses a PDF, extracts numeric values, and uses Cosine Similarity 
    to map messy lab terminology to strict database terminology.
    """
    extracted_results = {}
    
    # 1. Convert standard database names into mathematical vectors
    marker_embeddings = model.encode(db_markers, convert_to_tensor=True)
    
    raw_text = ""
    try:
        # 2. Extract raw text from the PDF document
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    raw_text += text + "\n"
    except Exception as e:
        print(f"Extraction Error: {e}")
        return extracted_results

    # 3. Parse lines using Regex to isolate numeric test results
    lines = raw_text.split('\n')
    number_pattern = re.compile(r'\b\d+(?:\.\d+)?\b')
    
    for line in lines:
        if len(line.strip()) < 3:
            continue
            
        matches = list(number_pattern.finditer(line))
        if not matches:
            continue
            
        # 4. Semantic Matching Loop
        for match in matches:
            value_str = match.group()
            value = float(value_str)
            
            # Isolate the surrounding text as the "Context" (e.g., "Serum 25-OH Vit D")
            context_text = line.replace(value_str, '').strip()
            if len(context_text) < 3:
                continue
                
            # Convert context to vector and apply Cosine Similarity formula
            text_embedding = model.encode(context_text, convert_to_tensor=True)
            cosine_scores = util.cos_sim(text_embedding, marker_embeddings)[0]
            
            # Identify the highest scoring database match
            best_match_idx = torch.argmax(cosine_scores).item()
            best_score = cosine_scores[best_match_idx].item()
            
            # Confidence Threshold: 0.70 allows for variations without capturing garbage data
            if best_score > 0.70:
                matched_name = db_markers[best_match_idx]
                
                # Assign the first matched value (prevents capturing trailing reference ranges)
                if matched_name not in extracted_results:
                    extracted_results[matched_name] = value

    return extracted_results
def identify_supplement_from_image(image_path: str, fundamental_supplements: list) -> dict:
    """Reads text via OCR and maps it using Semantic NLP. Bulletproof version."""
    try:
        # 1. Try OpenCV for advanced contrast, fallback to basic PIL if cv2 is missing
        raw_text = ""
        try:
            import cv2
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
            custom_config = r'--oem 3 --psm 11'
            raw_text = pytesseract.image_to_string(thresh, config=custom_config)
        except ImportError:
            print("⚠️ OpenCV (cv2) not installed. Using basic PIL fallback for OCR.")
            from PIL import Image
            custom_config = r'--oem 3 --psm 11'
            raw_text = pytesseract.image_to_string(Image.open(image_path), config=custom_config)

        # Clean the text
        cleaned_text = " ".join(raw_text.split())
        print(f"\n--- TESSERACT OCR SAW: '{cleaned_text}' ---\n")
        
        # 2. Honest Error Handling
        if len(cleaned_text) < 3:
            return {"status": "error", "message": "Text unreadable. Please ensure good lighting and hold the bottle steady."}

        # 3. Standard NLP Matching
        supp_embeddings = model.encode(fundamental_supplements, convert_to_tensor=True)
        words = cleaned_text.split()
        best_match, highest_score = None, 0
        
        for i in range(len(words)):
            for j in range(1, 4):
                if i + j <= len(words):
                    chunk = " ".join(words[i:i+j])
                    chunk_embedding = model.encode(chunk, convert_to_tensor=True)
                    scores = util.cos_sim(chunk_embedding, supp_embeddings)[0]
                    max_score_idx = torch.argmax(scores).item()
                    max_score = scores[max_score_idx].item()
                    
                    if max_score > highest_score:
                        highest_score = max_score
                        best_match = fundamental_supplements[max_score_idx]

        print(f"--- AI MATCH CONFIDENCE: {highest_score * 100:.1f}% for '{best_match}' ---")

        if highest_score > 0.65:
            return {"status": "success", "is_fundamental": True, "match": best_match, "confidence": highest_score}
        else:
            fallback_guess = " ".join(words[:3]) if words else ""
            return {"status": "success", "is_fundamental": False, "raw_text": fallback_guess}

    except Exception as e:
        print(f"Vision Error: {e}")
        return {"status": "error", "message": f"Server vision error: {str(e)}"}