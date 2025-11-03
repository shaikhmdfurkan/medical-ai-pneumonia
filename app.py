import streamlit as st
import numpy as np
from PIL import Image
import time
import os

# Page setup
st.set_page_config(
    page_title="Pneumonia AI Detector", 
    page_icon="🏥",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #1f77b4;
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-title">🏥 AI Pneumonia Detection System</div>', unsafe_allow_html=True)
st.write("Upload a chest X-ray image for instant AI analysis")

# Check if model file exists
model_exists = os.path.exists('pneumonia_model.h5')

# Load AI model
@st.cache_resource
def load_ai_model():
    if model_exists:
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model('pneumonia_model.h5')
            return model, True
        except Exception as e:
            st.error(f"Model loading error: {e}")
            return None, False
    else:
        return None, False

# Load the model
model, model_loaded = load_ai_model()

# Sidebar
with st.sidebar:
    st.header("🔬 System Status")
    
    if model_loaded:
        st.markdown('<div class="success-box">', unsafe_allow_html=True)
        st.success("✅ **AI MODEL ACTIVE**")
        st.write("Real AI predictions enabled")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ **DEMO MODE**")
        st.info("AI model file not found")
    
    st.header("📋 How to Use")
    st.write("""
    1. Upload chest X-ray image
    2. Click 'Analyze with AI'
    3. View results instantly
    """)
    
    st.header("⚠️ Important")
    st.error("""
    **FOR EDUCATION ONLY**
    
    Not for medical diagnosis.
    Always consult doctors.
    """)

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload X-Ray Image")
    uploaded_file = st.file_uploader(
        "Choose chest X-ray image", 
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Chest X-Ray", use_column_width=True)
        
        # Show image info
        st.write(f"**Image size:** {image.size[0]} × {image.size[1]} pixels")
        
        # Analyze button
        if model_loaded:
            analyze_clicked = st.button(
                "🧠 Analyze with AI", 
                type="primary",
                use_container_width=True
            )
        else:
            analyze_clicked = st.button(
                "🎭 Demo Analysis", 
                type="secondary",
                use_container_width=True
            )

with col2:
    st.subheader("🔍 Analysis Results")
    
    if uploaded_file is not None and analyze_clicked:
        with st.spinner('🤖 AI is analyzing the X-ray image...'):
            # Progress bar
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.02)
                progress_bar.progress(i + 1)
            
            # Make prediction
            if model_loaded:
                try:
                    # Preprocess the image
                    img = image.resize((150, 150))
                    img_array = np.array(img) / 255.0
                    
                    # Handle different image formats
                    if len(img_array.shape) == 2:  # Grayscale
                        img_array = np.stack([img_array] * 3, axis=-1)
                    elif img_array.shape[2] == 4:  # RGBA
                        img_array = img_array[:, :, :3]
                    
                    # Add batch dimension
                    img_array = np.expand_dims(img_array, axis=0)
                    
                    # Make prediction
                    prediction = model.predict(img_array, verbose=0)
                    confidence = float(prediction[0][0])
                    
                    st.success("✅ AI Analysis Complete!")
                    
                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
                    confidence = 0.5
            else:
                # Demo mode
                confidence = np.random.uniform(0.2, 0.8)
                st.info("🎭 Demo analysis complete")
            
            # Display results
            st.markdown("---")
            pneumonia_percent = confidence * 100
            normal_percent = (1 - confidence) * 100
            
            if confidence > 0.5:
                st.error(f"## 🚨 PNEUMONIA SUSPECTED")
                st.metric(
                    label="Confidence Level", 
                    value=f"{pneumonia_percent:.1f}%",
                    delta="High Risk",
                    delta_color="inverse"
                )
                
                with st.expander("🩺 Recommended Actions", expanded=True):
                    st.write("""
                    - **Consult healthcare professional immediately**
                    - **Do not ignore these results**
                    - **Show this analysis to your doctor**
                    - **Follow up with proper medical tests**
                    """)
            else:
                st.success(f"## ✅ NO PNEUMONIA DETECTED")
                st.metric(
                    label="Confidence Level", 
                    value=f"{normal_percent:.1f}%",
                    delta="Low Risk"
                )
                
                with st.expander("💡 Health Information", expanded=True):
                    st.write("""
                    - **Continue regular health check-ups**
                    - **Consult doctor for any symptoms**
                    - **Maintain good respiratory health**
                    - **This result doesn't guarantee absence of disease**
                    """)
            
            # Confidence visualization
            st.markdown("---")
            st.subheader("📊 Confidence Distribution")
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.write(f"**Pneumonia Likelihood**")
                st.progress(float(confidence))
                st.write(f"{pneumonia_percent:.1f}%")
            with col_b:
                st.write(f"**Normal Likelihood**")
                st.progress(float(1 - confidence))
                st.write(f"{normal_percent:.1f}%")

# Footer
st.markdown("---")
if model_loaded:
    st.success("🟢 **REAL AI MODEL ACTIVE** - Your app is now powered by artificial intelligence!")
else:
    st.warning("🟡 **DEMO MODE** - Place 'pneumonia_model.h5' in your app folder for AI predictions")

st.caption("Built with TensorFlow & Streamlit | For Educational Purposes Only")