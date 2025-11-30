import cv2
import numpy as np
from PIL import Image
import pytesseract
import re

# allergen list
ALLERGENS = {
    'apples', 'avocados', 'bananas', 'beets', 'broccoli', 'carrots', 'cinnamon',
    'citrus', 'citrus fruits', 'cocoa', 'cocoa beans', 'coconut', 'coffee', 'corn',
    'cucumbers', 'flaxseed', 'garlic', 'gelatin', 'grapes', 'honey', 'kiwi',
    'lamb', 'legumes', 'beans', 'peas', 'lettuce', 'malt', 'mango', 'melons',
    'mint', 'mushrooms', 'nightshades', 'tomatoes', 'potatoes', 'eggplants',
    'tomatillos', 'peppers', 'nitrates', 'nitrites', 'pork', 'pineapple', 'pumpkin',
    'red meat', 'rice', 'strawberries', 'sugar', 'sunflower', 'turkey', 'vanilla',
    'xanthan gum'
}

def ocr_image(pil_image: Image.Image) -> str:
    # convert PIL to OpenCV image
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # thresholding or other preprocessing
    gray = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    processed = Image.fromarray(gray)
    text = pytesseract.image_to_string(processed, lang='eng')
    return text

def parse_ingredients(text: str) -> list[str]:
    text_lower = text.lower()
    if 'ingredients:' in text_lower:
        parts = re.split(r'ingredient[s]?:', text_lower)
        block = parts[1] if len(parts) >= 2 else text_lower
    else:
        block = text_lower
    items = re.split(r'[,;\n]', block)
    items = [itm.strip().strip('.') for itm in items if itm.strip()]
    return items

def detect_allergens(ingredients: list[str]) -> set[str]:
    found = set()
    for ingr in ingredients:
        for allergen in ALLERGENS:
            if allergen in ingr:
                found.add(allergen)
    return found



