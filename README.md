
# Image Recognition Model Using Google Teachable Machine

This repository documents the complete workflow for training an image recognition model with Teachable Machine by Google, exporting it in TensorFlow (Keras) format, and performing predictions with a Python script. The model classifies input images into two classes: **dog** and **cat**.

---

## Repository Contents

| File | Description |
|------|-------------|
| `Training.py` | Python script that loads the model and predicts the class of input images |
| `keras_model.h5` | The trained model exported from Teachable Machine (Keras format) |
| `labels.txt` | The class labels (`0 dog`, `1 cat`) |
| `cat.jpg`, `dog.jpg` | Test images used as input for the prediction script |
| `Train/` | Sample images used to train the model |
| `teachable_machine.png` | Screenshot of the Teachable Machine project and export dialog |
| `prediction_output.png` | Screenshot of the script execution and prediction output |

---

## Step 1: Training the Model with Teachable Machine

1. A new **Image Project** (Standard image model) was created on [Teachable Machine](https://teachablemachine.withgoogle.com/).
2. Two classes were defined: `dog` and `cat`.
3. Sample images were uploaded for each class (the images are included in the `Train/` directory).
4. The model was trained using the **Train Model** option.
5. The model was evaluated in the **Preview** panel using images that were not part of the training set; it distinguished the two classes correctly.

---

## Step 2: Exporting the Model in TensorFlow (Keras) Format

1. The **Export Model** option was selected.
2. Under the **TensorFlow** tab, the **Keras** conversion type was chosen.
3. **Download my model** produced an archive containing:
   - `keras_model.h5` — the trained model architecture and weights.
   - `labels.txt` — the class names:

```
0 dog
1 cat
```

The following screenshot shows the Teachable Machine project with the two trained classes and the export dialog with the Keras format selected:

<img width="2535" height="1277" alt="teachable_machine" src="https://github.com/user-attachments/assets/6b854a4d-e318-4975-ad63-fb9f7040a0e7" />

---

## Step 3: The Python Prediction Script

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

### How the script works

1. **Loading the model** — `load_model("keras_Model.h5", compile=False)` loads the exported Teachable Machine model. The `compile=False` argument is used because the model is required for inference only, not for further training.
2. **Loading the labels** — `labels.txt` is read into a list, so that prediction index `0` corresponds to `dog` and index `1` corresponds to `cat`.
3. **Preparing the input array** — the model expects a batch of shape `(1, 224, 224, 3)`: one RGB image of 224 × 224 pixels.
4. **Preprocessing each image**:
   - The image is opened and converted to RGB.
   - It is resized and center-cropped to **224 × 224** pixels using high-quality LANCZOS resampling.
   - Pixel values are **normalized** from the range `[0, 255]` to `[-1, 1]`, matching the normalization applied by Teachable Machine during training.
5. **Prediction** — `model.predict(data)` returns a probability for each class, and `np.argmax` selects the class with the highest probability.
6. **Output** — the predicted class name and its confidence score are printed.

---

## Step 4: Execution and Results

The script is executed from the project directory:

```bash
python Training.py
```

The model classified both test images correctly:

```
Class: cat
Confidence Score: 0.99964356
Class: dog
Confidence Score: 0.9879181
```

The following screenshot shows the script execution and the prediction output:

<img width="2557" height="1380" alt="prediction_output" src="https://github.com/user-attachments/assets/2a4b2c1b-309e-4c55-b25c-8f849caca33b" />

---

## Summary

| Requirement | Status |
|-------------|--------|
| Train an image recognition model with Teachable Machine (at least two classes) | Completed — `dog` and `cat` |
| Evaluate the model | Completed — tested in the Preview panel with unseen images |
| Download the model in TensorFlow (Keras) format | Completed — `keras_model.h5` and `labels.txt` |
| Write a Python script that loads the model and predicts the class of an input image | Completed — `Training.py` |
| Submit the script, the exported model files, and a screenshot of the output | Completed — all files are included in this repository |
