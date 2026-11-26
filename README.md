# Smart POI Recommender (ST-AdaGCL)

A Streamlit web application that recommends the next points of interest (POIs) a user is likely to visit, based on their past check-ins and the time of day. It serves the trained embeddings of **ST-AdaGCL-lite**, an adaptive graph contrastive model with time-slot context, trained on the Gowalla check-in dataset.

This app is part of the M.E. (Data Science) dissertation *Adaptive Graph Contrastive Representation Learning for Spatiotemporal-Aware Next Point-of-Interest Recommendation* (Department of Computer Engineering, AIT Pune). The model is trained and evaluated in the companion experiment repository [st-adagcl-poi](https://github.com/Aveden-Oltrax/st-adagcl-poi).

## Contents
1. [Features](#features)
2. [Requirements](#requirements)
3. [How to run: step by step](#how-to-run-step-by-step)
4. [Using the app](#using-the-app)
5. [Opening the app on another device](#opening-the-app-on-another-device)
6. [How it works](#how-it-works)
7. [Updating the model](#updating-the-model)
8. [Files](#files)
9. [Troubleshooting](#troubleshooting)
10. [Data and credits](#data-and-credits)

## Features
- Top-5 recommendations for any of the 29,858 Gowalla users, excluding places the user has already visited
- Time-of-day input: hour of day plus a Weekend switch (48 time slots)
- Interactive map: red markers are recommended places, blue markers are the user's recently visited places
- Results table with place names from OpenStreetMap
- A clear message for an invalid user ID
- Fast: one request is scored in a few milliseconds on a CPU. No GPU and no training are needed, because the trained model is included in `model/`.

## Requirements
- **Python 3.12**
- **Git**, to clone the repository
- **Internet connection:** the map tiles and the place names are loaded online. The recommendations themselves are computed offline.
- About 300 MB of disk space for the virtual environment
- Windows, Linux or macOS

## How to run: step by step
The commands are given for **Windows PowerShell**. On Linux or macOS, use the alternative shown in the comments.

### Step 1: Clone the repository
```powershell
git clone https://github.com/Aveden-Oltrax/st-adagcl-poi-app.git
cd st-adagcl-poi-app
```

### Step 2: Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
python --version                    # should print Python 3.12.x
```
If PowerShell refuses to run `Activate.ps1`, see [Troubleshooting](#troubleshooting).

### Step 3: Install the packages
```powershell
pip install -r requirements.txt
```
This installs Streamlit, pandas, NumPy, PyArrow, PyDeck and Requests (pinned versions).

### Step 4: Start the app
```powershell
streamlit run app.py
```
The terminal prints:
```
  Local URL: http://localhost:8501
  Network URL: http://<your IP>:8501
```
The app opens in your browser. If it does not, open http://localhost:8501 yourself. The first start takes a few seconds while the model loads.

### Step 5: Stop the app
Press **Ctrl+C** in the terminal.

Next time, only Steps 2 (activate) and 4 are needed:
```powershell
cd st-adagcl-poi-app
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## Using the app
1. Enter a **user ID** between 0 and 29857.
2. Choose the **hour of day** and tick **Weekend** if needed.
3. Click **Recommend**.

The table lists the 5 recommended places and the user's 10 most recent visits, with names and coordinates. On the map, red markers are recommendations and blue markers are visited places.

**Try this:**
- User **120** at **18:00** on a weekday, then the same user at **09:00** with Weekend ticked. Some of the recommendations change with the time of day.
- User ID **99999**. The app shows "Invalid user ID" instead of an error.

## Opening the app on another device
To let others on the same Wi-Fi network use the app (for example for a demonstration or a beta test), start it with:
```powershell
streamlit run app.py --server.address 0.0.0.0
```
Then share the **Network URL** printed in the terminal. If the other device cannot connect, allow Python through the Windows Firewall for private networks.

## How it works
1. The app loads the exported model from `model/`:
   - user embeddings (29,858 × 64)
   - POI embeddings (40,988 × 64)
   - time-slot embeddings (48 × 64)
   - POI coordinates
   - the training check-ins
2. The selected hour and the Weekend switch are mapped to one of 48 time slots: `slot = hour × 2 + weekend`. This is the same encoding the model was trained with.
3. The user's query is the user embedding plus the time-slot embedding. Every POI is scored by its dot product with the query.
4. POIs the user has already visited are excluded, and the 5 highest-scoring POIs are returned.
5. Place names are looked up with OpenStreetMap's Nominatim reverse-geocoding service.

The ranking is the same as in the training pipeline. A test in the experiment repository (`tests/test_app.py`) checks this.

## Updating the model
The `model/` folder is produced by `export_app.py` in the experiment repository [st-adagcl-poi](https://github.com/Aveden-Oltrax/st-adagcl-poi). With both repositories cloned side by side, run this in `st-adagcl-poi`:
```powershell
python train.py --model st_adagcl --dataset gowalla --seed 0 --save-emb --tag app_model
python export_app.py --tag app_model    # writes to ../st-adagcl-poi-app/model
```
Then restart the app.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface: inputs, table and map |
| `recommender.py` | Scoring: user + time-slot embedding, dot product with POI embeddings, visited POIs excluded, Top-K |
| `utils.py` | Place names via Nominatim reverse geocoding |
| `model/user_emb.npy`, `item_emb.npy`, `slot_emb.npy` | Trained user, POI and time-slot embeddings |
| `model/pois.parquet` | POI coordinates (latitude, longitude) |
| `model/history.parquet` | Training check-ins, used to exclude visited POIs and to show the history |
| `model/model.json` | Which model, dataset and seed were exported |
| `requirements.txt` | Package versions |
| `runtime.txt` | Python version, for hosting services |

## Troubleshooting
| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` in Command Prompt |
| `streamlit` is not recognised | Activate the virtual environment first (Step 2), or run `python -m streamlit run app.py` |
| `FileNotFoundError: model/...` | Run the app from inside the `st-adagcl-poi-app` folder, so that `model/` is found |
| Place names show "Unknown Location" | No internet connection, or the Nominatim service is busy; wait a moment and click Recommend again |
| The map stays empty | The map tiles need an internet connection |
| `Port 8501 is already in use` | Stop the other Streamlit window, or run `streamlit run app.py --server.port 8502` |

## Data and credits
- Gowalla check-in dataset (Cho, Myers and Leskovec, KDD 2011), used for research only. User IDs are pseudonymous numbers.
- Place names © OpenStreetMap contributors, via the Nominatim API.
- The user interface is based on the POI-RECOMMENDER demo by piyush-anand05 (https://github.com/piyush-anand05/POI-RECOMMENDER). It was extended to serve the trained ST-AdaGCL model with time-of-day input.
