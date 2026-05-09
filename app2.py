# pip install flask torch transformers shap PyPDF2 nltk scikit-learn

from flask import Flask, render_template, request
from transformers import BertForSequenceClassification, BertTokenizer
import torch
import PyPDF2
import pickle
import re
from nltk.corpus import stopwords
import nltk
import shap

# Download stopwords (run once)
nltk.download('stopwords')

app = Flask(__name__)

# =========================
# LOAD MODEL
# =========================
model = BertForSequenceClassification.from_pretrained('patient_model')
tokenizer = BertTokenizer.from_pretrained('patient_model')
label_encoder = pickle.load(open("label_encoder.pkl", 'rb'))


id2label = {i: label for i, label in enumerate(label_encoder.classes_)}

model.eval()
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    return_all_scores=True
)
classifier.model.config.id2label = id2label
classifier.model.config.label2id = {v: k for k, v in id2label.items()}
# DISEASE DATA (same as yours)
# =========================
disease_data = {
    "Peptic Ulcer Disease": {
        "description": "A sore that develops on the lining of the esophagus, stomach, or small intestine.",
        "medicines": ["Omeprazole", "Pantoprazole", "Ranitidine", "Esomeprazole", "Amoxicillin"],
        "specialists": ["Gastroenterologist", "General Physician", "Internal Medicine Specialist"]
    },
    "Type 2 Diabetes Mellitus": {
        "description": "A chronic condition that affects the way the body processes blood sugar (glucose).",
        "medicines": ["Metformin", "Glipizide", "Insulin", "Sitagliptin", "Canagliflozin"],
        "specialists": ["Endocrinologist", "Diabetologist", "Nutritionist"]
    },
    "Acute Myocardial Infarction": {
        "description": "A medical emergency where the blood flow to the heart is blocked.",
        "medicines": ["Aspirin", "Clopidogrel", "Statins", "Beta Blockers", "ACE Inhibitors"],
        "specialists": ["Cardiologist", "Emergency Medicine Specialist"]
    },
    "Chronic Obstructive Pulmonary Disease": {
        "description": "A group of lung diseases that block airflow and make breathing difficult.",
        "medicines": ["Tiotropium", "Albuterol", "Ipratropium", "Fluticasone", "Salmeterol"],
        "specialists": ["Pulmonologist", "General Physician", "Respiratory Therapist"]
    },
    "Cerebrovascular Accident (Stroke)": {
        "description": "A condition caused by the interruption of blood flow to the brain.",
        "medicines": ["Alteplase", "Aspirin", "Clopidogrel", "Warfarin", "Atorvastatin"],
        "specialists": ["Neurologist", "Rehabilitation Specialist", "Neurosurgeon"]
    },
    "Deep Vein Thrombosis": {
        "description": "A blood clot forms in a deep vein, usually in the legs.",
        "medicines": ["Warfarin", "Heparin", "Apixaban", "Dabigatran", "Rivaroxaban"],
        "specialists": ["Hematologist", "Vascular Surgeon", "Cardiologist"]
    },
    "Chronic Kidney Disease": {
        "description": "The gradual loss of kidney function over time.",
        "medicines": ["Erythropoietin", "Phosphate Binders", "ACE Inhibitors", "Diuretics", "Calcitriol"],
        "specialists": ["Nephrologist", "Dietitian", "Internal Medicine Specialist"]
    },
    "Community-Acquired Pneumonia": {
        "description": "A lung infection acquired outside of a hospital setting.",
        "medicines": ["Amoxicillin", "Azithromycin", "Clarithromycin", "Ceftriaxone", "Levofloxacin"],
        "specialists": ["Pulmonologist", "Infectious Disease Specialist", "General Physician"]
    },
    "Septic Shock": {
        "description": "A severe infection leading to dangerously low blood pressure.",
        "medicines": ["Norepinephrine", "Vancomycin", "Meropenem", "Hydrocortisone", "Dopamine"],
        "specialists": ["Intensivist", "Infectious Disease Specialist", "Emergency Medicine Specialist"]
    },
    "Rheumatoid Arthritis": {
        "description": "An autoimmune disorder causing inflammation in joints.",
        "medicines": ["Methotrexate", "Sulfasalazine", "Hydroxychloroquine", "Adalimumab", "Etanercept"],
        "specialists": ["Rheumatologist", "Orthopedic Specialist", "Physical Therapist"]
    },
    "Congestive Heart Failure": {
        "description": "A chronic condition where the heart doesn't pump blood effectively.",
        "medicines": ["ACE Inhibitors", "Beta Blockers", "Diuretics", "Spironolactone", "Digoxin"],
        "specialists": ["Cardiologist", "General Physician", "Cardiac Surgeon"]
    },
    "Pulmonary Embolism": {
        "description": "A blockage in one of the pulmonary arteries in the lungs.",
        "medicines": ["Heparin", "Warfarin", "Alteplase", "Rivaroxaban", "Dabigatran"],
        "specialists": ["Pulmonologist", "Hematologist", "Emergency Medicine Specialist"]
    },
    "Sepsis": {
        "description": "A life-threatening organ dysfunction caused by a dysregulated immune response to infection.",
        "medicines": ["Vancomycin", "Meropenem", "Piperacillin-Tazobactam", "Cefepime", "Dopamine"],
        "specialists": ["Infectious Disease Specialist", "Intensivist", "Emergency Medicine Specialist"]
    },
    "Liver Cirrhosis": {
        "description": "A late-stage liver disease caused by liver scarring and damage.",
        "medicines": ["Spironolactone", "Furosemide", "Lactulose", "Nadolol", "Rifaximin"],
        "specialists": ["Hepatologist", "Gastroenterologist", "Nutritionist"]
    },
    "Acute Renal Failure": {
        "description": "A sudden loss of kidney function.",
        "medicines": ["Diuretics", "Dopamine", "Calcium Gluconate", "Sodium Bicarbonate", "Epoetin"],
        "specialists": ["Nephrologist", "Critical Care Specialist", "Internal Medicine Specialist"]
    },
    "Urinary Tract Infection": {
        "description": "An infection in any part of the urinary system.",
        "medicines": ["Nitrofurantoin", "Ciprofloxacin", "Amoxicillin-Clavulanate", "Trimethoprim-Sulfamethoxazole", "Cephalexin"],
        "specialists": ["Urologist", "General Physician", "Infectious Disease Specialist"]
    },
    "Hypertension": {
        "description": "A condition in which the force of the blood against the artery walls is too high.",
        "medicines": ["Lisinopril", "Amlodipine", "Losartan", "Hydrochlorothiazide", "Metoprolol"],
        "specialists": ["Cardiologist", "General Physician", "Nephrologist"]
    },
    "Asthma": {
        "description": "A condition in which the airways narrow and swell, causing difficulty in breathing.",
        "medicines": ["Albuterol", "Fluticasone", "Montelukast", "Budesonide", "Salmeterol"],
        "specialists": ["Pulmonologist", "Allergist", "General Physician"]
    },
    "Gastroesophageal Reflux Disease (GERD)": {
        "description": "A digestive disorder where stomach acid irritates the esophagus.",
        "medicines": ["Omeprazole", "Esomeprazole", "Ranitidine", "Lansoprazole", "Pantoprazole"],
        "specialists": ["Gastroenterologist", "General Physician", "Dietitian"]
    }
}

# =========================
# CLEAN TEXT
# =========================
def clean_text(text):
    stop_words = set(stopwords.words('english'))

    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-zA-Z.,\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# =========================
# EXTRACT TEXT FROM FILE
# =========================
def extract_text(file):
    text = ""

    if file.filename.endswith(".pdf"):
        pdf_reader = PyPDF2.PdfReader(file)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text()

    elif file.filename.endswith(".txt"):
        text = file.read().decode("utf-8")

    return text

# =========================
# PREDICT FUNCTION
# =========================
def predict_disease(patient_note):
    patient_note = clean_text(patient_note)

    inputs = tokenizer(
        patient_note,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    predicted_label = torch.argmax(logits, dim=1).item()
    predicted_disease = label_encoder.inverse_transform([predicted_label])[0]

    return predicted_disease



def get_disease_details(disease_name):
    return disease_data.get(disease_name, {
        "description": "No details available",
        "medicines": [],
        "specialists": []
    })

# =========================
# SHAP EXPLAINER
# =========================
explainer = shap.Explainer(classifier)

# =========================
# EXTRACT KEYWORDS (NEW)
# =========================
def extract_keywords(shap_values, text, top_n=10):
    tokens = shap_values.data[0]
    values = shap_values.values[0]

    word_scores = list(zip(tokens, values))
    
    # sort by importance
    word_scores = sorted(word_scores, key=lambda x: abs(x[1]), reverse=True)

    clean_words = []
    for word, score in word_scores:
        word = word.replace("##", "")
        if len(word) > 2:
            clean_words.append((word, score))

    return clean_words[:top_n]

# =========================
# GET IMPORTANT WORDS
# =========================
def get_top_words(shap_values, text, top_n=5):
    words = text.split()

    # shap_values.values shape: (1, tokens, classes)
    values = shap_values.values[0]

    # sum importance across all classes
    importance = values.sum(axis=1)

    word_importance = list(zip(words, importance))

    # sort by absolute importance
    word_importance = sorted(
        word_importance,
        key=lambda x: abs(x[1]),
        reverse=True
    )

    return word_importance[:top_n]

# =========================
# ROUTES
# =========================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]

    if file:
        text = extract_text(file)

        if not text:
            return render_template("index.html", error="Could not read file")

        # Prediction
        disease = predict_disease(text)
        details = get_disease_details(disease)

        cleaned_text = clean_text(text)

# take only first 80 words
        cleaned_text = " ".join(cleaned_text.split()[:80])

        # Get prediction probabilities
        probs = classifier(cleaned_text)

# Ensure correct format
        if isinstance(probs, list) and isinstance(probs[0], list):
            probs = probs[0]

# If still not dict format → fallback
        if not isinstance(probs[0], dict):
    # Skip sorting (fallback to normal prediction)
            top_class = predict_disease(cleaned_text)
            class_index = classifier.model.config.label2id[top_class]
        else:
            sorted_preds = sorted(probs, key=lambda x: x['score'], reverse=True)
            top_class = sorted_preds[0]['label']
            class_index = classifier.model.config.label2id[top_class]

# Top predicted class
        top_class = sorted_preds[0]['label']

# Convert label → index
        class_index = classifier.model.config.label2id[top_class]

# SHAP Explanation
        shap_values = explainer([cleaned_text])

# Select only predicted class
        shap_for_class = shap_values[:, :, class_index]

# Generate visualization
        shap_html = shap.plots.text(
        shap_for_class[0],
        display=False,
        xmin=-0,
        xmax=0.5)
        keywords = extract_keywords(shap_for_class, cleaned_text)

        return render_template(
            "result.html",
            disease=disease,
            description=details["description"],
            medicines=details["medicines"],
            specialists=details["specialists"],
            shap_html=shap_html
        )

    return render_template("index.html", error="No file uploaded")

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)