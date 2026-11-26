# Smart POI Recommender (ST-AdaGCL)

A Streamlit web application that recommends the next points of interest (POIs) a user is likely to visit, based on their past check-ins and the time of day. It serves the embeddings of **ST-AdaGCL-lite**, an adaptive graph contrastive model with time-slot context, trained on the Gowalla check-in dataset.

This app is part of the M.E. (Data Science) dissertation *Adaptive Graph Contrastive Representation Learning for Spatiotemporal-Aware Next Point-of-Interest Recommendation* (Department of Computer Engineering, AIT Pune). The model is trained and evaluated in the companion experiment repository [st-adagcl-poi](https://github.com/Aveden-Oltrax/st-adagcl-poi).

## Features
- Top-5 recommendations for any of the 29,858 Gowalla users, excluding places the user has already visited
- Time-of-day input: hour of day plus a Weekend switch (48 time slots)
- Interactive map: red markers are recommended places, blue markers are recently visited places
- Results table with place names from OpenStreetMap (Nominatim reverse geocoding)
- A clear message for an invalid user ID

## Run locally
Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. Try user ID 120 at 18:00 on a weekday, then at 09:00 at the weekend.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface (inputs, table, map) |
| `recommender.py` | Scoring: user embedding + time-slot embedding, dot product with POI embeddings, visited POIs masked, Top-K |
| `utils.py` | Place names via Nominatim reverse geocoding |
| `model/` | Exported model: `user_emb.npy`, `item_emb.npy`, `slot_emb.npy`, POI coordinates (`pois.parquet`), training check-ins (`history.parquet`), `model.json` |

## Updating the model
The `model/` folder is produced by `export_app.py` in the experiment repository:

```bash
python train.py --dataset gowalla --model st_adagcl --save-emb
python export_app.py --out <path to this repo>/model
```

## Data and credits
- Gowalla check-in dataset (Cho, Myers and Leskovec, KDD 2011), used for research only; user IDs are pseudonymous numbers.
- Place names © OpenStreetMap contributors, via the Nominatim API.
- The user interface is based on the POI-RECOMMENDER demo by piyush-anand05 (https://github.com/piyush-anand05/POI-RECOMMENDER), extended to serve the trained ST-AdaGCL model with time-of-day input.
