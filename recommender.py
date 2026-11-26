import numpy as np
import pandas as pd

class Recommender:
    def __init__(self, df, user_emb, item_emb, slot_emb=None):
        self.df = df
        self.user_emb = user_emb
        self.item_emb = item_emb
        self.slot_emb = slot_emb

        # use the model's own ids when the data provides them; otherwise derive ids from raw ids
        if 'user_id' not in df or 'poi_id' not in df:
            self.df['user_id'] = df['user'].astype('category').cat.codes
            self.df['poi_id'] = df['poi'].astype('category').cat.codes
            self.poi_mapping = dict(enumerate(df['poi'].astype('category').cat.categories))
        else:
            self.poi_mapping = dict(zip(df['poi_id'], df['poi']))
        self.edges = self.df[['user_id', 'poi_id']].values

    def scores(self, user_id, slot=None):
        query = self.user_emb[user_id]
        if slot is not None and self.slot_emb is not None:
            query = query + self.slot_emb[slot]   # time-of-day context, as in ST-AdaGCL
        return query @ self.item_emb.T

    def recommend(self, user_id, top_k=5, slot=None):
        scores = self.scores(user_id, slot).copy()

        interacted = np.unique(self.get_user_history(user_id))
        scores[interacted] = -np.inf

        # never return already visited POIs, even if fewer than top_k remain
        top_k = min(top_k, len(scores) - len(interacted))
        return scores.argsort()[::-1][:top_k]

    def get_user_history(self, user_id):
        return self.edges[self.edges[:, 0] == user_id][:, 1]


def time_slot(hour, weekend):
    """Same 48-slot encoding as the training pipeline: hour of day x weekday/weekend."""
    return int(hour) * 2 + int(bool(weekend))
