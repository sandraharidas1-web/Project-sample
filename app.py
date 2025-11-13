import streamlit as st
import numpy as np
import pickle
import base64

# --------------------------------------------------------
# Load model and scaler
# --------------------------------------------------------
model = pickle.load(open('college_placement_model.pkl', 'rb'))
scaler = pickle.load(open('college_placement.pkl', 'rb'))

# --------------------------------------------------------
# Background Image Utility
# --------------------------------------------------------
def get_base64_of_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

def add_bg_image(image_path):
    base64_img = get_base64_of_image(image_path)
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{base64_img}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        .stApp::before {{
            content: "";
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0,0,0,0.4);
            z-index: -1;
        }}

        .css-18e3th9 {{
            background-color: rgba(255, 255, 255, 0.85);
            padding: 2rem;
            border-radius: 15px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# --------------------------------------------------------
# Main App
# --------------------------------------------------------
def main():
    local_image_path = r"C:\Users\AM COMPUTERS\Desktop\placement\place.jpeg"  # <-- Change path
    add_bg_image(local_image_path)

    st.title("🎓 College Placement Prediction System")
    st.markdown("### Enter the student details below to predict placement outcome:")

    # Input fields
    IQ_ = st.number_input("IQ", min_value=0.0, max_value=160.0, value=110.0)
    Prev_Sem_Result_ = st.slider("Previous Semester Result (0–100)", 0.0, 100.0, 75.0)
    CGPA_ = st.slider("CGPA (0–10)", 0.0, 10.0, 7.5)
    Academic_Performance_ = st.slider("Academic Performance Score (0–10)", 0.0, 10.0, 8.0)
    Internship_Experience_ = st.number_input("Number of Internships", min_value=0, max_value=5, value=1)
    Extra_Curricular_Score_ = st.slider("Extra Curricular Score (0–10)", 0.0, 10.0, 6.0)
    Communication_Skills_ = st.slider("Communication Skills (0–10)", 0.0, 10.0, 7.0)
    Projects_Completed_ = st.number_input("Projects Completed", min_value=0, max_value=10, value=2)

    if st.button("🔍 Predict Placement"):
        # Prepare input
        user_data = np.array([
            IQ_,
            Prev_Sem_Result_,
            CGPA_,
            Academic_Performance_,
            Internship_Experience_,
            Extra_Curricular_Score_,
            Communication_Skills_,
            Projects_Completed_
        ]).reshape(1, -1)

        # Scale input
        user_scaled = scaler.transform(user_data)

        # Predict
        prediction = model.predict(user_scaled)

        # Output
        if prediction[0] == 1:
            st.success("✅ The student is *LIKELY TO BE PLACED*.")
        else:
            st.error("❌ The student is *NOT LIKELY TO BE PLACED*.")

# --------------------------------------------------------
# Run App
# --------------------------------------------------------
if __name__ == "__main__":
    main()