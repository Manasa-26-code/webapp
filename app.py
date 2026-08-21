import streamlit as st
from PIL import Image
from transformers import pipeline
from collections import Counter

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Smart Waste Management",
    page_icon="♻️",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
}

.subtitle {
    text-align: center;
    font-size: 19px;
    margin-bottom: 30px;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #dddddd;
    text-align: center;
    margin-top: 10px;
}

.result-title {
    font-size: 17px;
}

.result-value {
    font-size: 28px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="main-title">♻️ AI Smart Waste Management</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered waste identification and smart bin recommendation'
    '</div>',
    unsafe_allow_html=True
)

# =========================================================
# WASTE INFORMATION
# =========================================================

WASTE_DATA = {

    "Organic": {
        "icon": "🟢",
        "bin": "GREEN BIN",
        "description": "Biodegradable waste that can be composted.",
        "advice": "Put food and plant waste into an organic/compost bin.",
        "keywords": [
            "banana",
            "apple",
            "orange",
            "fruit",
            "vegetable",
            "food",
            "bread",
            "cake",
            "pizza",
            "sandwich",
            "salad",
            "meat",
            "egg",
            "corn",
            "potato",
            "broccoli",
            "carrot"
        ]
    },

    "Recyclable": {
        "icon": "🔵",
        "bin": "BLUE BIN",
        "description": "Materials that can potentially be recycled.",
        "advice": "Clean the item and place it in the recyclable waste bin.",
        "keywords": [
            "bottle",
            "plastic",
            "paper",
            "cardboard",
            "carton",
            "can",
            "tin",
            "aluminum",
            "glass",
            "jar",
            "box",
            "container",
            "cup",
            "newspaper",
            "book",
            "packet"
        ]
    },

    "Hazardous / E-Waste": {
        "icon": "🔴",
        "bin": "RED BIN",
        "description": "Potentially hazardous materials and electronic waste.",
        "advice": "Do not place this in normal household waste. Use an authorized collection facility.",
        "keywords": [
            "battery",
            "cell",
            "computer",
            "laptop",
            "phone",
            "mobile",
            "electronic",
            "charger",
            "remote",
            "keyboard",
            "mouse",
            "television",
            "monitor",
            "chemical",
            "medicine",
            "syringe",
            "thermometer"
        ]
    },

    "General Waste": {
        "icon": "⚫",
        "bin": "BLACK BIN",
        "description": "Waste that cannot normally be recycled or composted.",
        "advice": "Place this item in the general waste bin.",
        "keywords": [
            "tissue",
            "napkin",
            "diaper",
            "rubber",
            "sponge",
            "wrapper",
            "dust",
            "trash",
            "garbage",
            "waste"
        ]
    }
}


# =========================================================
# LOAD AI MODEL
# =========================================================

@st.cache_resource
def load_model():

    model = pipeline(
        "image-classification",
        model="google/vit-base-patch16-224"
    )

    return model


# =========================================================
# FIND WASTE CATEGORY
# =========================================================

def determine_category(ai_label):

    label = ai_label.lower()

    for category, data in WASTE_DATA.items():

        for keyword in data["keywords"]:

            if keyword in label:
                return category

    return "General Waste"


# =========================================================
# SESSION HISTORY
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("⚙️ System Information")

    st.write("### AI Model")
    st.success("Vision Transformer")

    st.write("### Detection")
    st.info("Image Classification")

    st.write("### Waste Categories")

    st.write("🟢 Organic")
    st.write("🔵 Recyclable")
    st.write("🔴 Hazardous / E-Waste")
    st.write("⚫ General Waste")

    st.divider()

    st.write("### 📊 Session")

    st.metric(
        "Items Analyzed",
        len(st.session_state.history)
    )

    if st.button("🗑️ Clear History"):

        st.session_state.history = []

        st.rerun()


# =========================================================
# IMAGE INPUT
# =========================================================

st.header("📷 Step 1 — Provide Waste Image")

col1, col2 = st.columns(2)

with col1:

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

with col2:

    camera_file = st.camera_input(
        "Take a photo"
    )


# =========================================================
# SELECT IMAGE
# =========================================================

image = None

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

elif camera_file is not None:

    image = Image.open(camera_file).convert("RGB")


# =========================================================
# DISPLAY IMAGE
# =========================================================

if image is not None:

    st.divider()

    st.header("🖼️ Step 2 — Selected Image")

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:

        st.image(
            image,
            caption="Waste item",
            use_container_width=True
        )

    st.divider()

    # =====================================================
    # ANALYZE BUTTON
    # =====================================================

    if st.button(
        "🤖 ANALYZE WASTE",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "🤖 AI is analyzing the waste image..."
        ):

            try:

                classifier = load_model()

                predictions = classifier(image)

                # Highest probability prediction
                best_prediction = predictions[0]

                ai_label = best_prediction["label"]

                confidence = best_prediction["score"]

                category = determine_category(
                    ai_label
                )

                waste_info = WASTE_DATA[category]

                # Save result
                st.session_state.history.append(
                    {
                        "detected": ai_label,
                        "category": category,
                        "confidence": confidence
                    }
                )

                # =================================================
                # RESULTS
                # =================================================

                st.success(
                    "✅ Waste analysis completed!"
                )

                st.header("🔍 Step 3 — AI Analysis")

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.markdown(
                        f"""
                        <div class="result-card">

                        <div class="result-title">
                        AI Detection
                        </div>

                        <div class="result-value">
                        {ai_label.title()}
                        </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with col2:

                    st.markdown(
                        f"""
                        <div class="result-card">

                        <div class="result-title">
                        Confidence
                        </div>

                        <div class="result-value">
                        {confidence * 100:.1f}%
                        </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with col3:

                    st.markdown(
                        f"""
                        <div class="result-card">

                        <div class="result-title">
                        Waste Category
                        </div>

                        <div class="result-value">
                        {waste_info["icon"]} {category}
                        </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                # =================================================
                # BIN RECOMMENDATION
                # =================================================

                st.header("♻️ Step 4 — Smart Bin Recommendation")

                st.markdown(
                    f"""
                    <div class="result-card">

                    <div class="result-title">
                    Recommended Bin
                    </div>

                    <div class="result-value">
                    {waste_info["icon"]}
                    {waste_info["bin"]}
                    </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.info(
                    "💡 " + waste_info["advice"]
                )

                st.write(
                    "**Category description:** "
                    + waste_info["description"]
                )

                # =================================================
                # CONFIDENCE WARNING
                # =================================================

                if confidence < 0.50:

                    st.warning(
                        "⚠️ The AI confidence is relatively low. "
                        "Please manually verify the item before disposal."
                    )

                elif confidence < 0.75:

                    st.warning(
                        "⚠️ The AI has moderate confidence. "
                        "Manual verification is recommended."
                    )

                else:

                    st.success(
                        "🎯 The AI has high confidence in its prediction."
                    )

                # =================================================
                # OTHER PREDICTIONS
                # =================================================

                st.header("🔎 Other AI Predictions")

                for prediction in predictions[:5]:

                    label = prediction["label"]

                    score = prediction["score"]

                    st.write(
                        f"**{label.title()}** — "
                        f"{score * 100:.2f}%"
                    )

                    st.progress(
                        float(score)
                    )

            except Exception as error:

                st.error(
                    "❌ An error occurred while running the AI model."
                )

                st.code(
                    str(error)
                )


# =========================================================
# STATISTICS DASHBOARD
# =========================================================

st.divider()

st.header("📊 Waste Management Dashboard")

if len(st.session_state.history) == 0:

    st.info(
        "Analyze some waste items to see statistics here."
    )

else:

    categories = [
        item["category"]
        for item in st.session_state.history
    ]

    counts = Counter(categories)

    # =====================================================
    # METRICS
    # =====================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Items",
            len(categories)
        )

    with col2:

        st.metric(
            "🟢 Organic",
            counts.get("Organic", 0)
        )

    with col3:

        st.metric(
            "🔵 Recyclable",
            counts.get("Recyclable", 0)
        )

    with col4:

        st.metric(
            "🔴 Hazardous",
            counts.get("Hazardous / E-Waste", 0)
        )

    # =====================================================
    # CHART
    # =====================================================

    st.subheader("Waste Distribution")

    chart_data = {
        "Organic": counts.get("Organic", 0),
        "Recyclable": counts.get("Recyclable", 0),
        "Hazardous / E-Waste": counts.get(
            "Hazardous / E-Waste", 0
        ),
        "General Waste": counts.get(
            "General Waste", 0
        )
    }

    st.bar_chart(chart_data)

    # =====================================================
    # HISTORY
    # =====================================================

    st.subheader("🕒 Detection History")

    for number, item in enumerate(
        reversed(st.session_state.history),
        start=1
    ):

        st.write(
            f"{number}. "
            f"**{item['detected'].title()}** → "
            f"{item['category']} "
            f"({item['confidence'] * 100:.1f}%)"
        )


# =========================================================
# ENVIRONMENTAL INFORMATION
# =========================================================

st.divider()

st.header("🌱 Why Smart Waste Management?")

col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("♻️ Recycling")

    st.write(
        "Correct waste separation helps recyclable "
        "materials reach recycling facilities."
    )

with col2:

    st.subheader("🌱 Composting")

    st.write(
        "Organic waste can be converted into "
        "useful compost instead of being sent to landfill."
    )

with col3:

    st.subheader("🔋 E-Waste")

    st.write(
        "Electronic and hazardous waste requires "
        "special handling to reduce environmental risks."
    )


# =========================================================
# PROJECT FLOW
# =========================================================

st.divider()

st.header("🔄 System Workflow")

st.write(
    """
    📷 **Camera / Image**
    
    ↓
    
    🤖 **AI Image Classification**
    
    ↓
    
    🔍 **Waste Identification**
    
    ↓
    
    ♻️ **Waste Category**
    
    ↓
    
    🗑️ **Smart Bin Recommendation**
    
    ↓
    
    📊 **Waste Statistics**
    """
)

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Smart Waste Management — Project Prototype"
)