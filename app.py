import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk

from recommender import Recommender, time_slot
from utils import get_place_name

# --- config ---
st.set_page_config(page_title="POI Recommender", layout="wide")

# --- load model exported by adagcl-exp/export_app.py (ST-AdaGCL trained on Gowalla) ---
@st.cache_resource
def load_model():
    history = pd.read_parquet("model/history.parquet")
    pois = pd.read_parquet("model/pois.parquet").set_index("iid")
    user_emb = np.load("model/user_emb.npy")
    item_emb = np.load("model/item_emb.npy")
    slot_emb = np.load("model/slot_emb.npy")
    return Recommender(history, user_emb, item_emb, slot_emb), pois

rec, pois = load_model()
num_users = rec.user_emb.shape[0]

# --- UI ---
st.title("🌍 Smart POI Recommender")
st.caption("ST-AdaGCL: adaptive graph contrastive learning with time-of-day context, with real-world mapping")

user_id = st.number_input(f"Enter User ID (0 - {num_users - 1})", min_value=0, step=1)
c1, c2 = st.columns(2)
with c1:
    hour = st.selectbox("Hour of day", list(range(24)), index=12, format_func=lambda h: f"{h:02d}:00")
with c2:
    weekend = st.checkbox("Weekend")

if st.button("Recommend"):

    if user_id >= num_users:
        st.error("Invalid user ID")
    else:
        recs = rec.recommend(user_id, slot=time_slot(hour, weekend))
        history = rec.get_user_history(user_id)

        rec_coords, hist_coords = [], []
        rec_table, hist_table = [], []

        # --- recommendations ---
        for pid in recs:
            lat, lon = float(pois.at[pid, 'lat']), float(pois.at[pid, 'lon'])
            name = get_place_name(lat, lon)

            rec_coords.append([lat, lon])
            rec_table.append({"Type": "Recommended", "Name": name, "Lat": lat, "Lon": lon})

        # --- history (most recent first) ---
        for pid in history[:10]:
            lat, lon = float(pois.at[pid, 'lat']), float(pois.at[pid, 'lon'])
            name = get_place_name(lat, lon)

            hist_coords.append([lat, lon])
            hist_table.append({"Type": "Visited", "Name": name, "Lat": lat, "Lon": lon})

        col1, col2 = st.columns([1, 2])

        # --- table ---
        with col1:
            st.dataframe(pd.DataFrame(rec_table + hist_table))

        # --- map ---
        with col2:
            map_df = pd.DataFrame(rec_coords + hist_coords, columns=["lat", "lon"])

            center_lat = map_df["lat"].mean()
            center_lon = map_df["lon"].mean()

            rec_layer = pdk.Layer(
                "ScatterplotLayer",
                data=pd.DataFrame(rec_coords, columns=["lat", "lon"]),
                get_position='[lon, lat]',
                get_radius=80000,
                get_fill_color=[255, 0, 0],
            )

            hist_layer = pdk.Layer(
                "ScatterplotLayer",
                data=pd.DataFrame(hist_coords, columns=["lat", "lon"]),
                get_position='[lon, lat]',
                get_radius=80000,
                get_fill_color=[0, 0, 255],
            )

            view_state = pdk.ViewState(
                latitude=center_lat,
                longitude=center_lon,
                zoom=2.5,
            )

            st.pydeck_chart(pdk.Deck(
                layers=[rec_layer, hist_layer],
                initial_view_state=view_state,
            ))

        st.markdown("🔴 Recommended | 🔵 Visited")
