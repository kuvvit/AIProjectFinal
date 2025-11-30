import cv2
import pytesseract
from pytesseract import Output
from PIL import Image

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


def highlight_allergens(img_path, out_path=None, min_confidence=50):
    # load image via OpenCV
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # run OCR with bounding‑box data
    data = pytesseract.image_to_data(rgb, output_type=Output.DICT, lang='eng')

    n = len(data['text'])
    overlay = img.copy()

    for i in range(n):
        word = data['text'][i].strip().lower()
        conf = int(data['conf'][i]) if data['conf'][i].isdigit() else -1
        if not word:
            continue
        # simple matching: exact match with allergen keyword
        if word in ALLERGENS and conf >= min_confidence:
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 255), -1)  # red fill

    alpha = 0.4
    highlighted = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    if out_path:
        cv2.imwrite(out_path, highlighted)

    cv2.imshow("Allergen Highlight", highlighted)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return highlighted

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python highlight_allergens.py path/to/label_image.jpg [out_image.jpg]")
    else:
        inp = sys.argv[1]
        out = sys.argv[2] if len(sys.argv) >= 3 else None
        highlight_allergens(inp, out_path=out)

