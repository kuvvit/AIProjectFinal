import streamlit as st
from PIL import Image
import numpy as np
import cv2
from pytesseract import pytesseract, image_to_data, Output

# allergen list
ALLERGENS = {
    'apples', 'avocados', 'bananas', 'beets', 'broccoli', 'carrots',
    'cinnamon', 'citrus', 'citrus fruits', 'cocoa', 'cocoa beans',
    'coconut', 'coffee', 'corn', 'cucumbers', 'flaxseed', 'garlic',
    'gelatin', 'grapes', 'honey', 'kiwi', 'lamb', 'legumes', 'beans',
    'peas', 'lettuce', 'malt', 'mango', 'melons', 'mint', 'mushrooms',
    'nightshades', 'tomatoes', 'potatoes', 'eggplants', 'tomatillos',
    'peppers', 'nitrates', 'nitrites', 'pork', 'pineapple', 'pumpkin',
    'red meat', 'rice', 'strawberries', 'sugar', 'sunflower', 'turkey',
    'vanilla', 'xanthan gum'
}

def highlight_allergens(pil_img, min_conf=50):
    # Convert to OpenCV image (BGR)
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    data = image_to_data(rgb, output_type=Output.DICT, lang='eng')

    overlay = img.copy()
    n = len(data['text'])

    for i in range(n):
        word = data['text'][i].strip().lower()
        conf = data['conf'][i]
        try:
            conf = int(conf)
        except:
            conf = -1
        if not word:
            continue
        if word in ALLERGENS and conf >= min_conf:
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            # draw filled rectangle (red) over word
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 255), -1)

    alpha = 0.4
    annotated = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    # Convert back to RGB for Streamlit
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return annotated

def extract_text_from_pil(pil_img):
    return pytesseract.image_to_string(pil_img, lang='eng')

def parse_ingredients(text):
    text_lower = text.lower()
    if 'ingredients:' in text_lower:
        parts = text_lower.split('ingredients:', 1)
        ingredient_text = parts[1]
    else:
        ingredient_text = text_lower
    items = [item.strip().strip('.').strip() for item in ingredient_text.replace('\n', ',').split(',')]
    return [it for it in items if it]

def detect_allergens(ingredients):
    found = set()
    for ingr in ingredients:
        for a in ALLERGENS:
            if a in ingr:
                found.add(a)
    return found

st.title("Food‑Label Allergen Detector 🥫")

uploaded_file = st.file_uploader("Upload a food label image", type=['png','jpg','jpeg'])
if uploaded_file:
    pil_image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Image")
    st.image(pil_image, use_column_width=True)

    annotated = highlight_allergens(pil_image)
    st.subheader("Detected Allergens (highlighted)")
    st.image(annotated, use_column_width=True)

    ocr_text = extract_text_from_pil(pil_image)
    ingredients = parse_ingredients(ocr_text)
    allergens = detect_allergens(ingredients)

    st.subheader("Parsed Ingredients")
    st.write(ingredients)

    st.subheader("Allergens Found")
    if allergens:
        for a in sorted(allergens):
            st.write("⚠️", a)
    else:
        st.write("None (based on simple matching)")





