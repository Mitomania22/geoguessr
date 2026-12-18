# CSCI1409 Final Project — Geoguessr Country Classifier (Option A)

## 1. Research Question
How much better is a pretrained CNN (fine-tuned) than a CNN trained from scratch
when tested on real street-level screenshots of 5 countries?

## 2. Classes (5)
us, uk, russia, japan, netherlands

## 3. Labeling Rules & Unclear Cases
- **Primary rule:** Each screenshot is labeled by the country of the Street View /
  Panorama location metadata from which it was captured.
- **Excluded screenshots (label error / ambiguous):**
  - Images containing an obvious giveaway (a large visible national flag, or a
    "Welcome to [country]" sign that fills the frame).
  - Images taken exactly at a border where the country is ambiguous.
- **Example of a VALID image:** A residential street in Osaka with Japanese signage
  and typical Japanese power poles → labeled `japan`.
- **Example of an EXCLUDED image:** A close-up of a "Welcome to Russia" border sign
  → discarded, not used in any split.
- **UI elements:** All screenshots were cropped to remove the viewer UI (compass, 
  logo) so the model cannot cheat by reading the interface.

## 4. Data Sources & Splitting
- **Test set (150 screenshots):** Collected by me on 17-18.12.2026. 30 per country, from at
  least 3 different cities per country, varied weather and time of day.
  **Committed to GitHub BEFORE any training code was written** (see commit history).
- **Training / Validation set:** 460 train + 111 val screenshots from
  [Mapillary], from locations NOT used in the test set. Split 80% train / 20% validation.
- **Leakage control:** No screenshot from the same Street View location appears in
  two different splits. Test locations were chosen on a different day than train/val.

## 5. Models Compared
- **Baseline:** Small CNN trained from scratch.
- **Main model:** ResNet18 / MobileNetV2, fine-tuned. Also tested as a frozen
  feature extractor.
- **Regularization test:** Data augmentation (on vs. off).

## 6. AI Use Statement
I used ChatGPT to explain PyTorch Dataset concepts, debug training-loop errors, and
review the grammar of this README. I wrote all model architecture, training, and
evaluation code myself, and I understand every line in this repository.

## 7. Error Analysis (10 Misclassified Test Images)

Out of 150 test images, the Fine-Tuned ResNet18 model misclassified 49 (Test Accuracy: 67.3%). Below is an analysis of 10 specific errors, grouped by their root cause:

### Group 1: Angle / Perspective (360° Panoramic Distortion)
- **Error 1:** True: Japan, Pred: UK
- **Error 4:** True: Japan, Pred: UK
- **Error 6:** True: Japan, Pred: UK
- **Cause:** These test images are equirectangular 360-degree panoramas, not standard Street View photos. The severe geometric distortion at the top and bottom of the image (warped roads and skies) breaks the spatial features the CNN learned during training. 

### Group 2: Look-alike Classes (Shared Rural/Nature Aesthetics)
- **Error 2:** True: Japan, Pred: Netherlands (Flat rural railway track)
- **Error 3:** True: Japan, Pred: Russia (Highway with green cliffs)
- **Error 8:** True: Netherlands, Pred: UK (Flat overcast rural road)
- **Error 9:** True: Netherlands, Pred: Russia (Dirt path through pine forest)
- **Error 10:** True: Netherlands, Pred: UK (Grassy coastal dune path)
- **Cause:** When images lack distinct urban architecture (like Japanese vending machines or Dutch canals), the model relies on generic features like "green grass" or "pine trees." It confuses the Netherlands with the UK due to shared flat, overcast weather, and confuses rural areas with Russia due to pine forests.

### Group 3: Background Clutter & Light
- **Error 5:** True: Japan, Pred: US (Park with rocks)
- **Cause:** The image is a generic park. Without distinct cultural markers, the model's background filters associate the green trees and rocks with the US parks seen in training.
- **Error 7:** True: Japan, Pred: Russia (Dark valley road)
- **Cause:** Low light and heavy shadows in a deep valley obscure the road markings and surrounding architecture, causing the model to default to a darker, gloomier class (Russia).