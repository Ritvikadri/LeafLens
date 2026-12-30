# LeafLens

**Live app:** https://leaf-lens-ai.streamlit.app/

## How it was trained
- **Dataset:** PlantVillage Dataset, from `https://www.kaggle.com/datasets/emmarex/plantdisease` on Kaggle.
- **Split:** 70% training, 15% validation, 15% testing, stratified by class (seed 42).
- **Preprocessing:** images resized to 224 x 224 and normalized.
- **Augmentation:** random crop and zoom, flips, rotation and colour changes, on training images only.
- **Model:** EfficientNet-B0 pretrained on ImageNet. The final layer was trained for 3 epochs, then the whole network was fine-tuned for 7 epochs.
- **Model selection:** the epoch with the best validation macro F1 was saved.
- **Test results:** 99.47% accuracy and 99.34% macro F1 on 8,146 images.

## Uses
- Farmers and gardeners can do a quick first check of a leaf.
- Students can learn how AI supports agriculture.
- Developers can use it as a starting point for crop health tools.

## Limitations
- It only recognizes the plants and diseases in its 38 classes.
- Training photos have plain backgrounds, so accuracy on field photos will likely be lower.
- Photos of the same leaf may be in both training and testing, which can raise the test score.
- It cannot tell that a photo is not a leaf.
- Some heatmaps highlight the background, so the model may partly rely on it.
- The advice is general guidance. Confirm with an agriculture expert before spraying.
