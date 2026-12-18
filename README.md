# CSCI1409 Final Project — Geoguessr Country Classifier (Option A)

## 1. Research Question
How much better is a pretrained CNN (fine-tuned) than a CNN trained from scratch
when tested on real street-level screenshots of 5 countries?

## 2. Classes (5)
United States of, uk, russia, japan, netherlands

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