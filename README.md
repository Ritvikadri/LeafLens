# LeafLens: automated plant disease detection

LeafLens is a deep learning web app that detects plant diseases from a leaf photo. Built with PyTorch and Streamlit, it uses an EfficientNet-B0 model to classify 38 healthy and diseased leaf classes, reaching 99.47% accuracy on PlantVillage test images. It shows a confidence score, a Grad-CAM heatmap and a suggested action for the detected disease.

## Results (EfficientNet-B0, 8,146 test images)
| Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|
| 99.47% | 99.41% | 99.27% | 99.34% |

Full outputs are in `results/`; the write-up is `Project_Report.docx`.

## Run the app
    pip install -r requirements.txt
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repository, including `efficientnet.pt` (about 17 MB).
2. Sign in at share.streamlit.io with GitHub and create an app.
3. Choose the repository and branch, set the main file to `app.py`, and deploy.
4. Add the live link here: **Live app:** _not deployed yet_

## Train (Kaggle GPU)
1. Create a notebook and add the dataset `abdallahalidev/plantvillage-dataset`.
2. Set Accelerator to GPU and turn Internet on (for pretrained weights).
3. Upload `common.py` and `train.py` as a dataset, then run:

       !cp /kaggle/input/**/common.py /kaggle/input/**/train.py .
       !python train.py --arch baseline
       !python train.py

## Evaluate a saved model
    python evaluate.py --data path/to/color --model efficientnet.pt
    python evaluate.py --data path/to/color --model baseline.pt

## Method
- Resize to 224x224; scale to 0-1, then normalize with ImageNet mean and standard deviation.
- Augmentation on training images only: random zoom/crop, flips, rotation, colour and brightness jitter.
- Stratified 70/15/15 split, seed 42.
- Baseline 4-block CNN, then EfficientNet-B0: 3 epochs head only, 7 fine-tuning.
- Best epoch chosen by validation macro F1.

## Limitations
- PlantVillage photos have plain backgrounds, so accuracy on field photos will be lower.
- A random split may put photos of the same leaf in both train and test.
- Some heatmaps highlight the background, so the model may rely partly on it.
- There is no "not a leaf" class: unrelated photos still receive a plant label.
- Advice is general guidance, not a prescription.
