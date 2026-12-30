"""Suggested action for each disease class.

General guidance only: product registration and dose differ by crop and country.
"""
SPRAY = " Use only products registered for this crop and follow the label."

ACTIONS = {
    "Apple___Apple_scab": ("Clear fallen leaves and prune for airflow. A captan or myclobutanil fungicide can protect new growth.", True),
    "Apple___Black_rot": ("Prune out cankers and remove mummified fruit. Ask about a captan-based fungicide.", True),
    "Apple___Cedar_apple_rust": ("Remove nearby juniper galls where possible. Myclobutanil is a common fungicide option.", True),
    "Cherry_(including_sour)___Powdery_mildew": ("Improve airflow. Sulfur or myclobutanil are common options.", True),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": ("Rotate crops and manage residue. A strobilurin (azoxystrobin) or triazole fungicide may help if spreading.", True),
    "Corn_(maize)___Common_rust_": ("Monitor spread and prefer resistant hybrids. Azoxystrobin or propiconazole may help in severe cases.", True),
    "Corn_(maize)___Northern_Leaf_Blight": ("Rotate crops and prefer resistant hybrids. Ask about azoxystrobin or propiconazole.", True),
    "Grape___Black_rot": ("Remove infected fruit and leaves. Mancozeb or myclobutanil are common options.", True),
    "Grape___Esca_(Black_Measles)": ("There is no reliable cure. Prune out infected wood in dry weather and disinfect tools.", False),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": ("Remove affected leaves. A mancozeb or copper fungicide may help.", True),
    "Orange___Haunglongbing_(Citrus_greening)": ("No spray cures this. Report it to an agriculture officer, remove infected trees and control psyllid insects.", False),
    "Peach___Bacterial_spot": ("Avoid overhead watering. Ask about copper timing, because copper can injure peach leaves.", True),
    "Pepper,_bell___Bacterial_spot": ("Remove badly affected plants, avoid handling wet leaves and ask about a copper bactericide.", True),
    "Potato___Early_blight": ("Remove affected leaves and rotate crops. Mancozeb or chlorothalonil are common protectants.", True),
    "Potato___Late_blight": ("Act quickly, as it spreads fast. Destroy infected plants and ask about mancozeb or a cymoxanil mixture.", True),
    "Squash___Powdery_mildew": ("Improve airflow. Potassium bicarbonate or sulfur can help; test sulfur first, as some squash are sensitive.", True),
    "Strawberry___Leaf_scorch": ("Remove old infected leaves and water at soil level. Ask about a captan fungicide.", True),
    "Tomato___Bacterial_spot": ("Avoid overhead watering and handling wet plants. Ask about a copper bactericide.", True),
    "Tomato___Early_blight": ("Remove lower affected leaves and mulch. Mancozeb or chlorothalonil are common protectants.", True),
    "Tomato___Late_blight": ("Act quickly, as it spreads fast. Destroy infected plants and ask about mancozeb or a cymoxanil mixture.", True),
    "Tomato___Leaf_Mold": ("Lower humidity and increase spacing. Chlorothalonil is a common option.", True),
    "Tomato___Septoria_leaf_spot": ("Remove affected leaves. Chlorothalonil or copper fungicides are common options.", True),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("This is a mite pest. Wash leaf undersides and ask about neem oil or abamectin.", True),
    "Tomato___Target_Spot": ("Remove affected leaves and improve airflow. Chlorothalonil or azoxystrobin may help.", True),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("No spray cures this. Remove infected plants and control whiteflies.", False),
    "Tomato___Tomato_mosaic_virus": ("No spray cures this. Remove infected plants, wash hands, disinfect tools and use clean seed.", False),
}


def advice(label):
    if label.endswith("healthy"):
        return "No disease seen. Keep monitoring the plant."
    text, spray = ACTIONS[label]
    return text + (SPRAY if spray else "")
