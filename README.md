# Smart Fridge System

**Team 18: Bryce Hojo, Hiep Tran, Akshay Jayasinghe**

## Communication Protocol

All devices communicate via HTTP REST. The PC sends GET requests to the Raspberry Pi, which forwards them to the Jetson Nano. Responses go back the same way. Configuration on the Pi and PC is managed through `.env` which contains IP Address and API Keys. All devices must be on the same local network.

## How the System Works

1. User opens browser at http://localhost:8080 and clicks "Scan My Fridge"
2. PC sends GET to Raspberry Pi
3. Pi forwards GET to Jetson Nano
4. Jetson opens webcam, captures frame, runs YOLOv7 on the image to detect objects
5. Jetson returns back a JSON with bounding boxes and confidence scores
6. Pi filters out items below 75% confidence
7. Pi returns filtered report + image to PC (Website)
8. PC renders inventory in React UI with annotated camera image
9. User can ask LLM questions (Uses Groq API)
10. User clicks "Push to Firebase" → Inventory stored in Firestore Cloud

---

## Part 1: Training the Model (Google Colab + Roboflow)

Training is done on Google Colab because the Jetson Nano does not have enough memory to train. The trained weights (`best.pt`) are then transferred to the Jetson.

### 1.1 Get a Roboflow Dataset

1. Go to [universe.roboflow.com](https://universe.roboflow.com) and create a free account
2. Find a fridge food dataset (e.g. search "food detection" or "fridge")
3. Click **Dataset** in the left sidebar → **Download Dataset**
4. Select **YOLOv7 PyTorch** format
5. Choose **Show download code** — copy the Python snippet for later

### 1.2 Open Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Create a new notebook
3. Set runtime to GPU: **Runtime → Change runtime type → T4 GPU**

### 1.3 Clone YOLOv7 and Install Dependencies

```python
!git clone https://github.com/WongKinYiu/yolov7.git
%cd yolov7
!pip install -r requirements.txt
!pip install roboflow
```

### 1.4 Fix PyTorch 2.6+ Compatibility

Colab's PyTorch is newer than what YOLOv7 expects. Run this before training:

```python
!sed -i "s/torch.load(weights, map_location=device)/torch.load(weights, map_location=device, weights_only=False)/g" train.py
!sed -i "s/torch.load(ckpt_path, map_location=device)/torch.load(ckpt_path, map_location=device, weights_only=False)/g" train.py
!sed -i "s/torch.load(weights\[0\], map_location=device)/torch.load(weights[0], map_location=device, weights_only=False)/g" models/experimental.py
!sed -i "s/torch.load(w, map_location=device)/torch.load(w, map_location=device, weights_only=False)/g" models/experimental.py
```

### 1.5 Download Pretrained Weights

```python
!wget -q https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt
```

### 1.6 Download Dataset from Roboflow

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")
dataset = project.version(1).download("yolov7")
```

Replace the workspace, project, and version with your actual Roboflow values.

### 1.7 Train YOLOv7-Tiny

```python
!python train.py \
    --batch 16 \
    --cfg cfg/training/yolov7-tiny.yaml \
    --epochs 100 \
    --data {dataset.location}/data.yaml \
    --weights yolov7-tiny.pt \
    --img-size 640 640 \
    --cache-images \
    --device 0 \
    --workers 4 \
    --name fridge-tiny
```

Training takes 1-3 hours depending on dataset size. Do not close the Colab tab.

### 1.8 Re-save Weights for Jetson Compatibility

The Jetson Nano runs NumPy 1.19 which is incompatible with weights saved by Colab's NumPy 2.x. Downgrade NumPy in Colab before re-saving:

```python
!pip install numpy==1.26.4 --force-reinstall
```

**Restart the runtime:** Runtime → Restart session

Then run:

```python
%cd /content/yolov7

import numpy as np
print(np.__version__)  # Must say 1.26.4

import torch
import os

model = torch.load("runs/train/fridge-tiny/weights/best.pt", map_location="cpu", weights_only=False)
torch.save(model, "best_jetson.pt", pickle_protocol=4, _use_new_zipfile_serialization=False)

print("Saved! Size:", round(os.path.getsize("best_jetson.pt") / 1024 / 1024, 1), "MB")

from google.colab import files
files.download("best_jetson.pt")
```

Note: The training folder name may vary (e.g. `fridge-tiny`, `fridge-tiny2`). Check with `!ls runs/train/`.

### 1.9 Transfer Weights to Jetson Nano

Upload `best_jetson.pt` to Google Drive, then on the Jetson:

```bash
cd ~/fridge-detector/yolov7
pip3 install gdown
gdown "https://drive.google.com/file/d/YOUR_FILE_ID/view?usp=sharing" --fuzzy -O best.pt
```

---

## Part 2: Jetson Nano (Edge Device)

### Hardware
- NVIDIA Jetson Nano Developer Kit (4GB RAM)
- OBSBOT Tiny 2 Lite USB Webcam (Any USB Webcam should work)

### 2.1 Initial Setup

```bash
# Create swap space
sudo systemctl disable nvzramconfig
sudo fallocate -l 4G /mnt/4GB.swap
sudo chmod 600 /mnt/4GB.swap
sudo mkswap /mnt/4GB.swap
sudo su
echo "/mnt/4GB.swap swap swap defaults 0 0" >> /etc/fstab
exit
sudo reboot

# Set max performance mode
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 2.2 Install Dependencies

```bash
sudo apt-get update
sudo apt-get upgrade -y
sudo apt-get install -y python3-pip python3-dev libjpeg-dev \
    libopenblas-dev libopenmpi-dev libomp-dev libfreetype6-dev git wget curl
python3 -m pip install -U pip
python3 -m pip install gdown
```

### 2.3 Install CUDA PyTorch

```bash
gdown "https://drive.google.com/file/d/1TqC6_2cwqiYacjoLhLgrZoap6-sVL2sd/view?usp=sharing" --fuzzy
python3 -m pip install ./torch-1.10.0a0+git36449ea-cp36-cp36m-linux_aarch64.whl

gdown "https://drive.google.com/file/d/1C7y6VSIBkmL2RQnVy8xF9cAnrrpJiJ-K/view?usp=sharing" --fuzzy
python3 -m pip install ./torchvision-0.11.0a0+fa347eb-cp36-cp36m-linux_aarch64.whl
```

### 2.4 Clone YOLOv7 Tiny

```bash
mkdir ~/fridge-detector
cd ~/fridge-detector

git clone https://github.com/WongKinYiu/yolov7.git
cd yolov7

pip3 install --upgrade pip setuptools wheel
pip3 install numpy==1.19.4 matplotlib

sed -i 's/^opencv-python/#opencv-python/' requirements.txt
sed -i 's/^torch/#torch/' requirements.txt
sed -i 's/^torchvision/#torchvision/' requirements.txt

pip3 install -r requirements.txt
python3 -m pip install cython pyyaml --upgrade
```

### 2.5 Start Edge Server

```bash
cd ~/fridge-detector/yolov7
python3 fridgeEdgeJetson.py --weights best.pt --port 5000 --camera 0
```

### 2.6 Test

```bash
curl http://<JETSON_IP>:5000/health
curl http://<JETSON_IP>:5000/scan
```

---

## Part 3: Raspberry Pi (Edge Middleware)

### Hardware
- Raspberry Pi 5

### 4.1 Install Dependencies

```bash
sudo apt update
sudo apt install python3-pip -y
pip3 install requests python-dotenv
```

### 3.2 Create .env File

```
JETSON_IP=<YOUR_JETSON_IP>
JETSON_PORT=5000
PI_IP=<YOUR_PI_IP>
PI_PORT=5001
```

### 3.3 Start Middleware

```bash
cd ~/fridge-project
python3 fridgeEdgePi.py
```

### 3.4 Test

```bash
curl http://<PI_IP>:5001/health
curl http://<PI_IP>:5001/scan
curl http://<PI_IP>:5001/raw
```

---

## Part 4: PC (Fog Layer — Cloud)

### Hardware
- Any PC or Mac

### 4.1 Install Dependencies

```bash
pip install flask requests python-dotenv firebase-admin
```

### 4.2 Get a Free Groq API Key

1. Go to [console.groq.com](https://console.groq.com)
2. Sign in with Google (no credit card required)
3. Click API Keys → Create API Key
4. Copy the key (starts with `gsk_...`)

### 4.3 Create .env File

```
PI_IP=<YOUR_PI_IP>
PI_PORT=5001
JETSON_IP=<YOUR_JETSON_IP>
JETSON_PORT=5000
GROQ_API_KEY=gsk_YOUR_KEY
WEB_PORT=8080
FIREBASE_CRED=./firebase-key.json
FIREBASE_PROJECT=your-project-id
```

### 4.4 Start the PC Application

```bash
cd ~/fridge-project
python3 fridgeFogApp.py
```

Open browser: http://localhost:8080

For testing without the Pi, set `PI_IP` to the Jetson's IP and `PI_PORT` to `5000` in `.env`.

---

## Part 5: Firebase (Cloud Layer)

### 5.1 Create Project

1. Go to [console.firebase.google.com](https://console.firebase.google.com)
2. Click "Create a project", name it, disable Analytics → Create

### 5.2 Enable Firestore

1. Left sidebar → Build → Firestore Database → Create database
2. Select "Start in test mode"
3. Pick a location → Enable

### 5.3 Get Credentials

1. Gear icon → Project settings → Service accounts tab
2. Click "Generate new private key"
3. Save the JSON file to your PC project folder
4. Update `FIREBASE_CRED` and `FIREBASE_PROJECT` in `.env`

---

## Startup Sequence

Start devices in this order:

```bash
# 1. Jetson Nano (must start first — loads ML model)
cd ~/fridge-detector/yolov7
python3 fridgeEdgeJetson.py --weights best.pt --port 5000 --camera 0

# 2. Raspberry Pi (needs Jetson running)
cd ~/fridge-project
python3 fridgeEdgePi.py

# 3. PC (needs Pi running)
cd ~/fridge-project
python3 fridgeFogApp.py

# 4. Open browser
http://localhost:8080
```