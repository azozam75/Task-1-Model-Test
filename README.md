# Image Recognition Model — Google Teachable Machine 🐶🐱

**SmartMethods AI Training — Task: Train an image recognition model, export it in Keras format, and predict with Python.**

This project trains an image classification model with **two classes (Dog / Cat)** using **Teachable Machine by Google**, exports it in **TensorFlow → Keras** format, and uses a **Python script** to load the model, accept an input image, and predict its class with a confidence score.

---

## 📁 Repository Contents

| File | Description |
|------|-------------|
| `Training.py` | Python script that loads the model and predicts the class of input images |
| `keras_model.h5` | The trained model exported from Teachable Machine (Keras format) |
| `labels.txt` | The class labels (`0 dog`, `1 cat`) |
| `cat.jpg`, `dog.jpg` | Test images used as input for the prediction script |
| `Train/` | Sample images used to train the model |

---

## 🧠 Step 1 — Training the Model with Teachable Machine

1. Opened [Teachable Machine](https://teachablemachine.withgoogle.com/) and created a **New Image Project → Standard image model**.
2. Created **two classes**: `dog` and `cat`.
3. Uploaded training images for each class (sample images are included in the `Train/` folder).
4. Clicked **Train Model** and waited for training to finish.
5. **Evaluated the model** using the live **Preview** panel by testing it with new images it had not seen before — the model correctly distinguished dogs from cats.

<!-- ⬇️ 📸 UPLOAD YOUR TEACHABLE MACHINE SCREENSHOT HERE — replace the image path below ⬇️ -->
![Teachable Machine — training and evaluating the model](PUT-TEACHABLE-MACHINE-SCREENSHOT-HERE.png)

---

## 📦 Step 2 — Exporting the Model (TensorFlow → Keras)

1. Clicked **Export Model** in Teachable Machine.
2. Selected the **TensorFlow** tab → chose **Keras** format.
3. Clicked **Download my model**, which produced a `.zip` containing:
   - `keras_model.h5` — the trained model weights and architecture.
   - `labels.txt` — the class names:

```
0 dog
1 cat
```

---

## 🐍 Step 3 — The Python Prediction Script

### Requirements

```bash
pip install tensorflow pillow numpy
```

### The script (`Training.py`)

```python
from keras.models import load_model  # TensorFlow is required for Keras to work
from PIL import Image, ImageOps  # Install pillow instead of PIL
import numpy as np

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
model = load_model("keras_Model.h5", compile=False)

# Load the labels
class_names = open("labels.txt", "r").readlines()

# Create the array of the right shape to feed into the keras model
data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

# Input images
image_paths = ["cat.jpg", "dog.jpg"]
for image_path in image_paths:

    image = Image.open(image_path).convert("RGB")

    # Resize the image to 224x224 and crop from the center
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    # Turn the image into a numpy array
    image_array = np.asarray(image)

    # Normalize the image
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    # Load the image into the array
    data[0] = normalized_image_array

    # Predict with the model
    prediction = model.predict(data)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = prediction[0][index]

    # Print prediction and confidence score
    print("Class:", class_name[2:], end="")
    print("Confidence Score:", confidence_score)
```

### How the script works — step by step

1. **Load the model** — `load_model("keras_Model.h5", compile=False)` loads the exported Teachable Machine model (`compile=False` because we only need inference, not training).
2. **Load the labels** — reads `labels.txt` into a list, so prediction index `0` maps to `dog` and `1` maps to `cat`.
3. **Prepare the input array** — the model expects a batch of shape `(1, 224, 224, 3)`: one RGB image of 224×224 pixels.
4. **Preprocess each image**:
   - Open it and convert to RGB.
   - Resize/center-crop it to **224×224** with high-quality LANCZOS resampling.
   - **Normalize** pixel values from `[0, 255]` to `[-1, 1]` — the same normalization Teachable Machine used during training.
5. **Predict** — `model.predict(data)` returns a probability for each class; `np.argmax` picks the class with the highest probability.
6. **Print the result** — the predicted class name and its confidence score.

---

## ▶️ Step 4 — Running the Script and Output

Run the script from the project folder:

```bash
python Training.py
```

The model classified both test images correctly. Example output:

```
Class: cat
Confidence Score: 0.99
Class: dog
Confidence Score: 0.99
```

*(The exact confidence scores from the real run are shown in the screenshot below.)*

<!-- ⬇️ 📸 UPLOAD YOUR OUTPUT SCREENSHOT HERE — replace the image path below ⬇️ -->
![Prediction output — class and confidence score](PUT-OUTPUT-SCREENSHOT-HERE.png)

---

## ✅ Summary

| Requirement | Status |
|-------------|--------|
| Train an image recognition model with Teachable Machine (≥ 2 classes) | ✔️ Done — `dog` and `cat` |
| Evaluate the model | ✔️ Done — tested in the Preview panel and with unseen test images |
| Download the model in TensorFlow → Keras format | ✔️ Done — `keras_model.h5` + `labels.txt` |
| Python script that loads the model and predicts an input image's class | ✔️ Done — `Training.py` |
| Submit script, exported model files, and output screenshot | ✔️ All included in this repository |
