import streamlit as st
import numpy as np
import cv2
import joblib
from PIL import Image
from skimage.feature import local_binary_pattern
import os
from datetime import datetime

# ---------------------------------
# PAGE CONFIG
# ---------------------------------
st.set_page_config(
    page_title="Chef's Vision - Food Classifier",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------
# CSS
# ---------------------------------
st.markdown("""
<style>
/* Import fonts */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700;800&family=Poppins:wght@300;400;500;600&family=Dancing+Script:wght@400;500;600;700&display=swap');

/* Main background */
.stApp {
    background: linear-gradient(135deg, #F5E6D3 0%, #E8D5B7 100%);
    background-attachment: fixed;
}

/* container */
.main-container {
    max-width: 1400px;
    margin: 0 auto;
    padding: 20px;
}

/* Hero section */
.hero {
    background: linear-gradient(135deg, #2C1810 0%, #3E2723 100%);
    padding: 45px 40px;
    border-radius: 30px;
    color: #F5E6D3;
    box-shadow: 0 15px 35px rgba(0,0,0,0.2);
    margin-bottom: 35px;
    text-align: center;
    border: 1px solid rgba(212, 165, 116, 0.3);
    position: relative;
    overflow: hidden;
}

.hero::before {
    content: "✨";
    position: absolute;
    top: 20px;
    left: 30px;
    font-size: 2rem;
    opacity: 0.3;
}

.hero::after {
    content: "✨";
    position: absolute;
    bottom: 20px;
    right: 30px;
    font-size: 2rem;
    opacity: 0.3;
}

.hero h1 {
    margin: 0;
    font-size: 3.2rem;
    font-weight: 700;
    letter-spacing: 3px;
    font-family: 'Playfair Display', serif;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero .subtitle {
    font-size: 1.2rem;
    font-family: 'Dancing Script', cursive;
    margin-top: 15px;
    opacity: 0.95;
    letter-spacing: 1px;
}

/* Card styling */
.card {
    background: #FFFDF9;
    padding: 30px;
    border-radius: 24px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    border: 1px solid #E8DCC8;
    margin-bottom: 25px;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    position: relative;
}

.card::before {
    content: "❦";
    position: absolute;
    top: -12px;
    left: 30px;
    background: #FFFDF9;
    padding: 0 10px;
    color: #D4A574;
    font-size: 1.2rem;
    font-family: serif;
}

.card:hover {
    transform: translateY(-5px);
    box-shadow: 0 15px 40px rgba(0,0,0,0.15);
}

/* Section titles */
.section-title {
    font-size: 1.6rem;
    font-weight: 600;
    color: #2C1810;
    margin-bottom: 25px;
    padding-bottom: 15px;
    border-bottom: 2px solid #D4A574;
    display: inline-block;
    font-family: 'Playfair Display', serif;
    letter-spacing: 1.5px;
    position: relative;
}

.section-title::before {
    content: "✦ ";
    color: #D4A574;
    font-size: 1.3rem;
}

.section-title::after {
    content: " ✦";
    color: #D4A574;
    font-size: 1.3rem;
}

/* Result card */
.result {
    background: linear-gradient(135deg, #FFF8F0 0%, #FDF5E6 100%);
    padding: 35px;
    border-radius: 24px;
    text-align: center;
    margin-top: 20px;
    border: 2px solid #D4A574;
    box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    animation: fadeInUp 0.6s cubic-bezier(0.4, 0, 0.2, 1);
    position: relative;
}

.result::before,
.result::after {
    content: "❦";
    position: absolute;
    font-size: 1.5rem;
    color: #D4A574;
    opacity: 0.5;
}

.result::before {
    top: 10px;
    left: 20px;
}

.result::after {
    bottom: 10px;
    right: 20px;
}

@keyframes fadeInUp {
    from {
        transform: translateY(40px);
        opacity: 0;
    }
    to {
        transform: translateY(0);
        opacity: 1;
    }
}

.result h3 {
    font-family: 'Dancing Script', cursive;
    font-size: 1.8rem;
    color: #2C1810;
    margin-bottom: 15px;
}

/* Prediction badge */
.badge {
    background: linear-gradient(135deg, #D4A574 0%, #C4956A 100%);
    color: #FFFDF9;
    padding: 18px 35px;
    border-radius: 60px;
    display: inline-block;
    font-size: 1.6rem;
    font-weight: 600;
    margin-top: 15px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    font-family: 'Playfair Display', serif;
    letter-spacing: 2px;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.2);
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { 
        transform: scale(1);
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    }
    50% { 
        transform: scale(1.02);
        box-shadow: 0 12px 30px rgba(212, 165, 116, 0.4);
    }
}

/* Button styling */
.stButton > button {
    background: linear-gradient(135deg, #8B7355 0%, #6B5340 100%);
    color: #FFFDF9;
    border: none;
    padding: 14px 40px;
    font-size: 1.1rem;
    font-weight: 500;
    border-radius: 50px;
    transition: all 0.3s;
    letter-spacing: 2px;
    font-family: 'Poppins', sans-serif;
    text-transform: uppercase;
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
}

.stButton > button:hover {
    background: linear-gradient(135deg, #9B8365 0%, #7B6340 100%);
    transform: translateY(-3px);
    box-shadow: 0 8px 20px rgba(107, 83, 64, 0.3);
    letter-spacing: 3px;
}

/* File uploader */
.stFileUploader {
    border: 2px dashed #D4A574;
    border-radius: 20px;
    padding: 25px;
    background: rgba(212, 165, 116, 0.05);
    font-family: 'Poppins', sans-serif;
}

.stFileUploader:hover {
    border-color: #8B7355;
    background: rgba(139, 115, 85, 0.08);
}

/* Category tags */
.category-tag {
    background: linear-gradient(135deg, #FDF5E6 0%, #FFF8F0 100%);
    color: #5C4033;
    padding: 8px 18px;
    border-radius: 30px;
    display: inline-block;
    margin: 6px;
    font-size: 0.9rem;
    font-weight: 500;
    transition: all 0.3s;
    border: 1px solid #E8DCC8;
    cursor: pointer;
    font-family: 'Poppins', sans-serif;
    letter-spacing: 0.5px;
}

.category-tag:hover {
    background: linear-gradient(135deg, #D4A574 0%, #C4956A 100%);
    color: #FFFDF9;
    border-color: #D4A574;
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(212, 165, 116, 0.3);
}

.category-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    gap: 12px;
    margin-top: 20px;
}

/* Expander styling */
.streamlit-expanderHeader {
    background: linear-gradient(135deg, #FDF5E6 0%, #FFF8F0 100%);
    border-radius: 16px;
    font-weight: 600;
    color: #2C1810;
    border: 1px solid #E8DCC8;
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    letter-spacing: 1px;
    transition: all 0.3s;
}

.streamlit-expanderHeader:hover {
    background: linear-gradient(135deg, #F5E6D3 0%, #FDF5E6 100%);
    transform: translateX(5px);
}

/* Text styles */
.new-text {
    font-family: 'Playfair Display', serif;
    color: #2C1810;
    line-height: 1.5;
}

.cursive-text {
    font-family: 'Dancing Script', cursive;
    color: #D4A574;
    font-size: 1.3rem;
}

.small-text {
    font-size: 0.85rem;
    font-family: 'Poppins', sans-serif;
    color: #8B7355;
}

/* Divider */
.new-divider {
    border: none;
    height: 2px;
    background: linear-gradient(to right, transparent, #D4A574, #D4A574, transparent);
    margin: 30px 0;
    position: relative;
}

.new-divider::before {
    content: "❦";
    position: absolute;
    left: 50%;
    top: -12px;
    transform: translateX(-50%);
    background: #F5E6D3;
    padding: 0 15px;
    color: #D4A574;
    font-size: 1.2rem;
}

/* Footer */
.footer {
    background: linear-gradient(135deg, #2C1810 0%, #3E2723 100%);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    color: #F5E6D3;
    margin-top: 50px;
    font-family: 'Poppins', sans-serif;
    position: relative;
}

.footer p:first-child {
    font-family: 'Playfair Display', serif;
    font-size: 1rem;
    letter-spacing: 2px;
}

.footer p:last-child {
    font-size: 0.75rem;
    opacity: 0.7;
}

/* Menu card */
.menu-card {
    background: linear-gradient(135deg, #FFFDF9 0%, #FDF5E6 100%);
    border-radius: 20px;
    padding: 20px;
    border: 1px solid #E8DCC8;
    text-align: center;
    transition: all 0.3s;
    position: relative;
}

.menu-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 8px 20px rgba(0,0,0,0.1);
}

.menu-card span {
    font-size: 2rem;
}

.menu-card p {
    font-family: 'Playfair Display', serif;
    font-weight: 600;
    margin: 12px 0 8px 0;
    color: #2C1810;
}

.menu-card .desc {
    font-family: 'Poppins', sans-serif;
    font-size: 0.8rem;
    color: #6B5340;
    line-height: 1.4;
}

/* Welcome message */
.welcome-message {
    text-align: center;
    padding: 60px 20px;
    background: linear-gradient(135deg, #FDF5E6 0%, #FFF8F0 100%);
    border-radius: 20px;
    border: 1px solid #E8DCC8;
}

.welcome-message span:first-child {
    font-size: 4rem;
    display: block;
    margin-bottom: 15px;
}

.welcome-message .title {
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    color: #2C1810;
    margin: 10px 0;
}

.welcome-message .sub {
    font-family: 'Poppins', sans-serif;
    font-size: 0.9rem;
    color: #8B7355;
}

/* Image caption */
.image-caption {
    font-family: 'Poppins', sans-serif;
    font-size: 0.85rem;
    color: #8B7355;
    text-align: center;
    margin-top: 10px;
    font-style: italic;
}

/* Sidebar */
.sidebar-text {
    font-family: 'Poppins', sans-serif;
}

.sidebar-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    color: #2C1810;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# LOAD MODEL
# ---------------------------------
@st.cache_resource
def load_model():
    model_path = "food11_best_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        st.error("🍽️ Model file not found. Please ensure 'food11_best_model.pkl' is in the directory.")
        return None

# ---------------------------------
# FEATURE EXTRACTION (LBP)
# ---------------------------------
def extract_lbp_features(image_pil):
    """Extract LBP features from image"""
    img = np.array(image_pil)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))
    gray = cv2.equalizeHist(gray)
    
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    
    hist, _ = np.histogram(
        lbp.ravel(),
        bins=10,
        range=(0, 10)
    )
    
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)
    
    return hist.reshape(1, -1)

# ---------------------------------
# CLASS LABELS
# ---------------------------------
class_names = {
    0: "Bread",
    1: "Dairy Product",
    2: "Dessert",
    3: "Egg",
    4: "Fried Food",
    5: "Meat",
    6: "Noodles/Pasta",
    7: "Rice",
    8: "Seafood",
    9: "Soup",
    10: "Vegetables/Fruits"
}

# ---------------------------------
# MAIN CONTENT
# ---------------------------------
st.markdown('<div class="main-container">', unsafe_allow_html=True)

# Hero Section
st.markdown("""
<div class="hero">
    <h1>Chef's Vision</h1>
    <div class="subtitle">Where AI Meets Culinary Excellence</div>
</div>
""", unsafe_allow_html=True)

# Welcome message
st.markdown("""
<div style="text-align: center; margin-bottom: 30px;">
    <p class="cursive-text" style="font-size: 1.3rem;">
        "Upload a photo, and let our digital chef identify your dish"
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------
# TWO COLUMN LAYOUT
# ---------------------------------
left, right = st.columns([1.1, 0.9], gap="large")

# LEFT COLUMN - Upload
with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Upload Your Dish</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose an image to identify",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear photo of your food for best results"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, use_container_width=True)
        st.markdown('<div class="image-caption">✨ Your culinary masterpiece ✨</div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="welcome-message">
            <span>📸</span>
            <div class="title">Ready to Begin?</div>
            <div class="sub">Upload a photo to start</div>
            <div class="small-text" style="margin-top: 15px;">Supported formats: JPG, JPEG, PNG</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

# RIGHT COLUMN - Prediction
with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Chef&apos;s Identification</div>', unsafe_allow_html=True)
    
    # Category menu
    with st.expander("📖 View All Categories", expanded=False):
        st.markdown('<div class="category-grid">', unsafe_allow_html=True)
        for idx, name in class_names.items():
            st.markdown(f'<div class="category-tag">{name}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<hr class="new-divider">', unsafe_allow_html=True)
    
    # Prediction
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            predict_button = st.button("Identify Dish", use_container_width=True)
        
        if predict_button:
            with st.spinner("Analyzing your dish..."):
                import time
                time.sleep(0.5)
                
                features = extract_lbp_features(image)
                model = load_model()
                
                if model is not None:
                    prediction = model.predict(features)[0]
                    predicted_label = class_names[int(prediction)]
                    
                    st.markdown(f"""
                    <div class="result">
                        <h3>✨ Culinary Discovery ✨</h3>
                        <div class="badge">
                            {predicted_label}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.success(f"✓ Identified as {predicted_label}")
                else:
                    st.error("❌ Model unavailable")
    else:
        st.markdown("""
        <div style="text-align: center; padding: 70px 20px;">
            <span style="font-size: 3rem;">🍽️</span>
            <p class="new-text" style="font-size: 1.2rem; margin-top: 15px; color: #2C1810;">
                No Image Uploaded
            </p>
            <p class="small-text">
                Upload a photo to begin
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------
# ABOUT SECTION 
# ---------------------------------
st.markdown('<hr class="new-divider">', unsafe_allow_html=True)

# "Behind Our Technology" 
st.markdown("""
<div style="text-align: center; margin-bottom: 25px;">
    <p class="cursive-text" style="font-size: 1.5rem;">
        Behind Our Technology
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="menu-card">
        <span>🗐</span>
        <p>Food11 Dataset</p>
        <div class="desc">
        16,000+ images<br>
        11 categories
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="menu-card">
        <span>🔍︎</span>
        <p>LBP Features</p>
        <div class="desc">
        Texture analysis<br>
        Pattern recognition
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="menu-card">
        <span>𖣂</span>
        <p>Random Forest</p>
        <div class="desc">
        100 decision trees<br>
        High accuracy
        </div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------
# FOOTER
# ---------------------------------
st.markdown("""
<div class="footer">
    <p>Chef's Vision - Food Classification</p>
    <p style="font-size: 0.7rem; margin-top: 10px;">Michaela Amor O. Manalo | Hanna Julia T. Javier</p>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)