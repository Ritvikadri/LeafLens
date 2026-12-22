# LeafLens: automated plant disease detection

## 1. Train on Kaggle (free GPU)
1. Create a notebook and add the dataset `abdallahalidev/plantvillage-dataset`.
2. Set Accelerator to GPU and turn Internet on (needed for pretrained weights).
3. Upload `common.py` and `train.py` as a dataset, then run:

       !cp /kaggle/input/**/common.py /kaggle/input/**/train.py .
       !python train.py --arch baseline
       !python train.py

   If `cp` can't find the files, copy their paths from the Input panel.
4. Download `efficientnet.pt`, both reports and both confusion matrix images.

## 2. Run the app
Put `efficientnet.pt` next to `app.py`, then:

    pip install -r requirements.txt
    streamlit run app.py

## 3. Deploy
Push this folder (with `efficientnet.pt`) to GitHub, then create an app on
share.streamlit.io with `app.py` as the main file.

## Method
- Stratified 70/15/15 split, seed 42; augmentation on training images only.
- Baseline 4-block CNN, then EfficientNet-B0: 3 epochs head only, 7 fine-tuning.
- Best model chosen by validation macro F1; test set used once at the end.

## Limitations
- PlantVillage photos have plain backgrounds, so accuracy on field photos will be lower.
- A random split may put photos of the same leaf in both train and test.
- Advice is general guidance, not a prescription.
