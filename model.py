import json, keras, numpy as np

IMG_SIZE = (160, 160)

UA_NAMES = {
    "captain_america": "Капітан Америка",
    "hulk": "Халк",
    "iron_man": "Залізна Людина",
    "spider_man": "Людина-павук",
    "thor": "Тор",
}

with open("class_names.json", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)


def load_model():
    return keras.models.load_model("characters_model.keras")


def predict(model, image, top=3):
    x = np.array(image.convert("RGB").resize(IMG_SIZE), "float32")[None]
    probs = model.predict(x, verbose=0)[0]
    idx = probs.argsort()[::-1][:top]
    return [(i, UA_NAMES.get(CLASS_NAMES[i], CLASS_NAMES[i]), float(probs[i])) for i in idx]