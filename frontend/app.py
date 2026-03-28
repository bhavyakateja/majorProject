"""
Streamlit Frontend for KrishiDrishti AI
Interactive UI for Plant Disease Detection
"""

import streamlit as st
import requests
import base64
import json
from PIL import Image
import io
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.predictor import PlantDiseasePredictor
from inference.treatment_engine import get_treatment_recommendation
from reports.generate_pdf import generate_pdf_report


# Configure page
st.set_page_config(
    page_title="KrishiDrishti AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E7D32;
        text-align: center;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #558B2F;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .severity-mild {
        color: #4CAF50;
        font-weight: bold;
    }
    .severity-moderate {
        color: #FFC107;
        font-weight: bold;
    }
    .severity-severe {
        color: #FF9800;
        font-weight: bold;
    }
    .severity-critical {
        color: #F44336;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None
if 'uploaded_image' not in st.session_state:
    st.session_state.uploaded_image = None


# Sample class names
CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 
    'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy',
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot',
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 
    'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]


@st.cache_resource
def load_predictor():
    """Load the predictor model"""
    model_path = os.getenv("MODEL_PATH", "models/weights/best_model.pth")
    
    try:
        predictor = PlantDiseasePredictor(
            model_path=model_path,
            class_names=CLASS_NAMES,
            device='cuda'
        )
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def get_severity_color(severity_level):
    """Get color based on severity level"""
    colors = {
        'Mild': '#4CAF50',
        'Moderate': '#FFC107',
        'Severe': '#FF9800',
        'Critical': '#F44336'
    }
    return colors.get(severity_level, '#808080')


def display_results(result):
    """Display prediction results"""
    
    # Main Results
    st.markdown("---")
    st.markdown("## 📊 Detection Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="🦠 Detected Disease",
            value=result['disease'].replace('___', ' - ').replace('_', ' ')
        )
    
    with col2:
        confidence_pct = result['confidence'] * 100
        st.metric(
            label="🎯 Confidence",
            value=f"{confidence_pct:.1f}%"
        )
    
    with col3:
        severity_color = get_severity_color(result['severity_level'])
        st.markdown(f"""
        <div style='text-align: center;'>
            <p style='color: gray; font-size: 0.9rem; margin-bottom: 0.2rem;'>📈 Severity Level</p>
            <p style='color: {severity_color}; font-size: 2rem; font-weight: bold; margin: 0;'>
                {result['severity_level']}
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Severity Details
    st.markdown("---")
    st.markdown("### 🔍 Severity Analysis")
    
    severity_score = result['severity_score']
    st.progress(severity_score)
    st.caption(f"Severity Score: {severity_score*100:.1f}%")
    st.info(result['severity_description'])
    
    # Top Predictions
    st.markdown("---")
    st.markdown("### 📌 Top Predictions")
    
    for i, pred in enumerate(result['top_predictions'][:5], 1):
        disease_name = pred['class'].replace('___', ' - ').replace('_', ' ')
        confidence = pred['confidence'] * 100
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.write(f"**{i}. {disease_name}**")
        with col2:
            st.write(f"{confidence:.1f}%")
        
        st.progress(pred['confidence'])
    
    # Treatment Recommendations
    if 'treatment' in result:
        st.markdown("---")
        st.markdown("## 💊 Treatment Recommendations")
        
        treatment = result['treatment']
        
        # Primary Treatment
        st.markdown("### Primary Treatment")
        st.success(treatment['primary_treatment']['treatment'])
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Application Method:**")
            st.write(treatment['primary_treatment']['application'])
            st.markdown("**Frequency:**")
            st.write(treatment['primary_treatment']['frequency'])
        
        with col2:
            st.markdown("**Duration:**")
            st.write(treatment['primary_treatment']['duration'])
            st.markdown("**Estimated Cost:**")
            st.write(treatment['primary_treatment']['cost'])
        
        # Precautions
        st.markdown("### ⚠️ Precautions")
        for precaution in treatment['precautions']:
            st.write(f"• {precaution}")
        
        # Alternative Treatments
        if treatment['alternative_treatments']:
            st.markdown("### 🔄 Alternative Treatments")
            for alt in treatment['alternative_treatments']:
                st.write(f"• {alt}")
        
        # Preventive Measures
        st.markdown("### 🛡️ Preventive Measures")
        for measure in treatment['preventive_measures'][:5]:
            st.write(f"• {measure}")
    
    # Inference Stats
    st.markdown("---")
    st.markdown("### ⏱️ Performance Metrics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Inference Time", f"{result['inference_time']:.3f}s")
    with col2:
        st.metric("Image Size", f"{result['image_shape'][0]}x{result['image_shape'][1]}")
    with col3:
        st.metric("Channels", result['image_shape'][2])


def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🌱 KrishiDrishti AI</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Real-Time Vision Transformer Based Crop Health Monitoring System</p>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/plant.png", width=100)
        st.markdown("## Settings")
        
        use_api = st.checkbox("Use API Backend", value=False)
        api_url = ""
        
        if use_api:
            api_url = st.text_input("API URL", value="http://localhost:8000")
        
        st.markdown("---")
        st.markdown("## About")
        st.info(
            "KrishiDrishti AI uses advanced Vision Transformer technology "
            "to detect plant diseases early and provide actionable treatment recommendations."
        )
        
        st.markdown("---")
        st.markdown("### Features")
        st.markdown("""
        - 🔬 Multi-class disease detection
        - 📊 Severity estimation
        - 💊 Treatment recommendations
        - 🎨 Explainable AI (Attention maps)
        - 📄 PDF/JSON reports
        - 💬 Feedback system
        """)
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔍 Detection", "📚 Information", "💬 Feedback"])
    
    with tab1:
        st.markdown("## Upload Plant Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of the plant leaf"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.session_state.uploaded_image = image
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("### Original Image")
                st.image(image, use_column_width=True)
            
            # Predict button
            if st.button("🚀 Analyze Image", type="primary"):
                with st.spinner("Analyzing image..."):
                    
                    if use_api and api_url:
                        # Use API
                        try:
                            # Convert image to base64
                            buffered = io.BytesIO()
                            image.save(buffered, format="PNG")
                            img_str = base64.b64encode(buffered.getvalue()).decode()
                            
                            # Make API request
                            response = requests.post(
                                f"{api_url}/predict",
                                json={
                                    "image_base64": img_str,
                                    "return_attention": True
                                }
                            )
                            
                            if response.status_code == 200:
                                result = response.json()
                                st.session_state.prediction_result = result
                            else:
                                st.error(f"API Error: {response.text}")
                        
                        except Exception as e:
                            st.error(f"Error connecting to API: {e}")
                    
                    else:
                        # Use local predictor
                        predictor = load_predictor()
                        
                        if predictor:
                            try:
                                result = predictor.predict(
                                    image,
                                    return_attention=True
                                )
                                
                                if result['success']:
                                    # Get treatment
                                    treatment = get_treatment_recommendation(
                                        result['disease'],
                                        result['severity_level']
                                    )
                                    result['treatment'] = treatment
                                    
                                    st.session_state.prediction_result = result
                                else:
                                    st.error(result.get('error', 'Prediction failed'))
                            
                            except Exception as e:
                                st.error(f"Prediction error: {e}")
                        else:
                            st.error("Model not loaded. Please check the setup.")
            
            # Display results if available
            if st.session_state.prediction_result:
                result = st.session_state.prediction_result
                
                with col2:
                    st.markdown("### Attention Heatmap")
                    if 'attention_overlay' in result:
                        st.image(result['attention_overlay'], use_column_width=True)
                    elif 'attention_overlay_base64' in result and result['attention_overlay_base64']:
                        # Decode base64 image
                        img_data = base64.b64decode(result['attention_overlay_base64'])
                        attention_img = Image.open(io.BytesIO(img_data))
                        st.image(attention_img, use_column_width=True)
                    else:
                        st.info("Attention map not available")
                
                # Display full results
                display_results(result)
                
                # Download options
                st.markdown("---")
                st.markdown("## 📥 Download Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # JSON download
                    json_data = json.dumps(result, indent=2, default=str)
                    st.download_button(
                        label="📄 Download JSON Report",
                        data=json_data,
                        file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )
                
                with col2:
                    # PDF download
                    if st.button("📄 Generate PDF Report"):
                        with st.spinner("Generating PDF..."):
                            try:
                                pdf_buffer = generate_pdf_report(
                                    result,
                                    st.session_state.uploaded_image
                                )
                                
                                st.download_button(
                                    label="📥 Download PDF",
                                    data=pdf_buffer,
                                    file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                    mime="application/pdf"
                                )
                            except Exception as e:
                                st.error(f"Error generating PDF: {e}")
    
    with tab2:
        st.markdown("## 📚 Disease Information")
        st.info("Select a disease to learn more about symptoms, causes, and prevention.")
        
        # Disease selector
        selected_disease = st.selectbox(
            "Select Disease",
            CLASS_NAMES,
            format_func=lambda x: x.replace('___', ' - ').replace('_', ' ')
        )
        
        if selected_disease:
            st.markdown(f"### {selected_disease.replace('___', ' - ').replace('_', ' ')}")
            
            # Get treatment info for all severity levels
            for severity in ['Mild', 'Moderate', 'Severe']:
                with st.expander(f"{severity} Severity"):
                    treatment = get_treatment_recommendation(selected_disease, severity)
                    
                    st.markdown("**Treatment:**")
                    st.write(treatment['primary_treatment']['treatment'])
                    
                    st.markdown("**Precautions:**")
                    for p in treatment['precautions']:
                        st.write(f"• {p}")
    
    with tab3:
        st.markdown("## 💬 Feedback")
        st.info("Your feedback helps us improve the system!")
        
        if st.session_state.prediction_result:
            result = st.session_state.prediction_result
            
            with st.form("feedback_form"):
                st.markdown("### Rate this prediction")
                
                rating = st.slider("Overall Rating", 1, 5, 3)
                
                correct = st.radio(
                    "Was the prediction correct?",
                    ["Yes", "No", "Not Sure"]
                )
                
                severity_feedback = st.radio(
                    "Was the severity assessment accurate?",
                    ["Accurate", "Underestimated", "Overestimated", "Not Sure"]
                )
                
                treatment_helpful = st.radio(
                    "Were the treatment recommendations helpful?",
                    ["Very Helpful", "Somewhat Helpful", "Not Helpful"]
                )
                
                comments = st.text_area("Additional Comments (Optional)")
                
                submitted = st.form_submit_button("Submit Feedback")
                
                if submitted:
                    st.success("Thank you for your feedback!")
                    st.balloons()
        else:
            st.warning("Please make a prediction first before providing feedback.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>"
        "KrishiDrishti AI v1.0 | Powered by Vision Transformers | Made with ❤️ for Farmers"
        "</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
