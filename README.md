# Melanoma Detective 🔍

Machine Learning application to help determine if a skin lesion appears Benign (0) or Malignant (1) using a Convolutional Neural Network (CNN) Computer Vision AI Model Using Pytorch/Torchvision NN Modules ❤️‍🩹

#

### Datasets Provided By:
Amna Ahmad: https://huggingface.co/datasets/ames27300/melanoma

#

### Disclaimer ⚠️
Educational AI project only. Not intended for medical diagnosis. The current model is a baseline demonstration and has not been validated for clinical use.

#

### Required Technologies
Python 3.12+

#

### Required Libraries

numpy  
pandas  
scikit-learn  
matplotlib  
seaborn  
requests  
streamlit==1.68.0  
torch  
torchvision  
Pillow  
safetensors  

#

### Model weights

The inference code loads `models/melanoma_cnn_model.safetensors`. Safetensors stores the model's tensor state dictionary and avoids loading arbitrary Python objects.

The original `models/melanoma_cnn_model.pth` is retained as a legacy backup. Training now writes both formats; Safetensors is the primary inference format.

To convert an existing state-dictionary checkpoint:

```bash
python scripts/convert_pth_to_safetensors.py models/melanoma_cnn_model.pth models/melanoma_cnn_model.safetensors
```

#

### Run the App - 2 options

#### Option 1 - Launch Deployed App (Recommended)

Visit https://melanoma-detective.streamlit.app/ to interact with this educational model. Contact burksbf@gmail.com if bandwidth for usage has been exceeded and I will generate a new instance.

#

#### Option 2 - Download/Install Files Locally

After downloading the ZIP folder and extracting files, open the root folder `MelanomaDetective` via Terminal (or equivalent) and create an environment:

```powershell
py -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Update pip:

```bash
python.exe -m pip install --upgrade pip
```

Open the root folder in your IDE of choice and choose the Python interpreter inside the project's `.venv\Scripts\python.exe` folder.
