"""Backend Serverless Python (FastAPI) untuk Vercel — Prediksi Link & Rekomendasi Teman LastFM Asia."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"
WEB_DATA_PATH = BASE_DIR / "web_data" / "app_data.json"
PUBLIC_DIR = BASE_DIR / "public"

app = FastAPI(
    title="LastFM Asia Link Prediction API",
    description="API Rekomendasi Teman Berbasis Graf & Machine Learning",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PurePythonGraphEngine:
    """Mesin inferensi graf & ML ringan dalam pure Python (tanpa dependensi berat)."""

    def __init__(self) -> None:
        with open(WEB_DATA_PATH, "r", encoding="utf-8") as f:
            self.data: Dict[str, Any] = json.load(f)

        self.num_nodes: int = int(self.data["summary"]["num_nodes"])
        self.node_countries: List[int] = self.data["node_countries"]
        self.node_community: List[int] = self.data["node_community"]
        self.pagerank: List[float] = self.data["pagerank"]
        self.emb_norm: List[List[float]] = self.data["embeddings_norm"]
        self.emb_raw: List[List[float]] = self.data["embeddings_raw"]
        self.feature_names: List[str] = self.data["feature_names"]
        self.lr = self.data["lr_model"]

        # Bangun adjacency set dari dataset/lastfm_asia_edges.csv
        self.neighbors: List[set[int]] = [set() for _ in range(self.num_nodes)]
        with open(DATA_DIR / "lastfm_asia_edges.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                u, v = int(row["node_1"]), int(row["node_2"])
                if u != v and 0 <= u < self.num_nodes and 0 <= v < self.num_nodes:
                    self.neighbors[u].add(v)
                    self.neighbors[v].add(u)

        self.degrees: List[int] = [len(nbrs) for nbrs in self.neighbors]
        self.inv_log_deg: List[float] = [
            (1.0 / math.log(d)) if d > 1 else 0.0 for d in self.degrees
        ]
        self.inv_deg: List[float] = [(1.0 / d) if d > 0 else 0.0 for d in self.degrees]

        # Muat daftar artis & bangun inverted index artist -> users untuk cosine similarity cepat
        with open(DATA_DIR / "lastfm_asia_features.json", "r", encoding="utf-8") as f:
            raw_artists = json.load(f)

        self.artist_sets: List[set[int]] = [set() for _ in range(self.num_nodes)]
        self.artist_to_users: Dict[int, List[int]] = {}
        for k, art_list in raw_artists.items():
            uid = int(k)
            if 0 <= uid < self.num_nodes:
                aset = {int(a) for a in art_list}
                self.artist_sets[uid] = aset
                for a in aset:
                    self.artist_to_users.setdefault(a, []).append(uid)

    def _shortest_path_inv(self, u: int, v: int, has_cn: bool, max_depth: int = 6) -> float:
        if u == v or v in self.neighbors[u]:
            return 1.0
        if has_cn:
            return 0.5
        if not self.neighbors[u] or not self.neighbors[v]:
            return 0.0

        visited_u = {u}
        visited_v = {v}
        q_u = deque([(u, 0)])
        q_v = deque([(v, 0)])
        dist_u = {u: 0}
        dist_v = {v: 0}

        while q_u and q_v:
            # Ekspansi sisi yang lebih kecil
            if len(q_u) <= len(q_v):
                curr, d = q_u.popleft()
                if d >= max_depth // 2:
                    continue
                for nxt in self.neighbors[curr]:
                    if nxt in dist_v:
                        return 1.0 / float(d + 1 + dist_v[nxt])
                    if nxt not in visited_u:
                        visited_u.add(nxt)
                        dist_u[nxt] = d + 1
                        q_u.append((nxt, d + 1))
            else:
                curr, d = q_v.popleft()
                if d >= max_depth // 2:
                    continue
                for nxt in self.neighbors[curr]:
                    if nxt in dist_u:
                        return 1.0 / float(d + 1 + dist_u[nxt])
                    if nxt not in visited_v:
                        visited_v.add(nxt)
                        dist_v[nxt] = d + 1
                        q_v.append((nxt, d + 1))
        return 0.0

    def extract_pair_features(self, u: int, v: int, discount_direct: bool = False) -> Tuple[List[float], List[int], int]:
        nbrs_u, nbrs_v = self.neighbors[u], self.neighbors[v]
        common = sorted(nbrs_u & nbrs_v) if len(nbrs_u) <= len(nbrs_v) else sorted(nbrs_v & nbrs_u)
        cn_val = float(len(common))
        aa_val = sum(self.inv_log_deg[w] for w in common)
        ra_val = sum(self.inv_deg[w] for w in common)

        du, dv = float(self.degrees[u]), float(self.degrees[v])
        if discount_direct and v in nbrs_u:
            du = max(0.0, du - 1.0)
            dv = max(0.0, dv - 1.0)

        deg_min = min(du, dv)
        deg_max = max(du, dv)
        pa_val = du * dv
        union = du + dv - cn_val
        jc_val = (cn_val / union) if union > 0.0 else 0.0
        pr_prod = self.pagerank[u] * self.pagerank[v]
        sp_inv = self._shortest_path_inv(u, v, has_cn=(cn_val > 0.0))

        art_u, art_v = self.artist_sets[u], self.artist_sets[v]
        shared_art = len(art_u & art_v) if len(art_u) <= len(art_v) else len(art_v & art_u)
        len_u, len_v = len(art_u), len(art_v)
        art_cos = (shared_art / math.sqrt(len_u * len_v)) if (len_u > 0 and len_v > 0) else 0.0
        art_union = len_u + len_v - shared_art
        art_jac = (shared_art / art_union) if art_union > 0 else 0.0

        same_country = 1.0 if self.node_countries[u] == self.node_countries[v] else 0.0
        cu, cv = self.node_community[u], self.node_community[v]
        same_comm = 1.0 if (cu == cv and cu >= 0) else 0.0

        eu_n, ev_n = self.emb_norm[u], self.emb_norm[v]
        emb_cos = sum(a * b for a, b in zip(eu_n, ev_n))
        eu_r, ev_r = self.emb_raw[u], self.emb_raw[v]
        emb_dot = sum(a * b for a, b in zip(eu_r, ev_r))

        vec = [
            cn_val, jc_val, aa_val, pa_val, ra_val,
            deg_min, deg_max, pr_prod, sp_inv,
            round(art_cos, 6), round(art_jac, 6), float(shared_art),
            same_country, same_comm,
            round(emb_cos, 6), round(emb_dot, 6),
        ]
        return vec, common, shared_art

    def predict_lr_proba(self, vec: List[float]) -> float:
        mean, scale, coef = self.lr["mean"], self.lr["scale"], self.lr["coef"]
        logit = self.lr["intercept"]
        for val, m, s, c in zip(vec, mean, scale, coef):
            z = (val - m) / (s if s != 0 else 1.0)
            logit += z * c
        logit = max(-30.0, min(30.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def explain_lr(self, vec: List[float]) -> List[Dict[str, Any]]:
        mean, scale, coef = self.lr["mean"], self.lr["scale"], self.lr["coef"]
        items = []
        for fname, raw_v, m, s, c in zip(self.feature_names, vec, mean, scale, coef):
            z = (raw_v - m) / (s if s != 0 else 1.0)
            items.append({
                "feature": fname,
                "raw_value": round(float(raw_v), 4),
                "contribution": round(float(z * c), 4),
            })
        items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return items

    def recommend(self, user_id: int, top_n: int = 10, same_country_only: bool = False) -> Dict[str, Any]:
        existing = self.neighbors[user_id] | {user_id}

        # 1. Kandidat 2-hop (friends-of-friends)
        two_hop = Counter()
        for nbr in self.neighbors[user_id]:
            for fof in self.neighbors[nbr]:
                if fof not in existing:
                    two_hop[fof] += 1
        top_2hop = [uid for uid, _ in two_hop.most_common(120)]

        # 2. Kandidat dengan selera artis mirip via inverted index
        art_overlap = Counter()
        for a in self.artist_sets[user_id]:
            for other in self.artist_to_users.get(a, ()):
                if other not in existing:
                    art_overlap[other] += 1
        len_u = max(len(self.artist_sets[user_id]), 1)
        top_art = sorted(
            art_overlap.keys(),
            key=lambda v: art_overlap[v] / math.sqrt(len_u * max(len(self.artist_sets[v]), 1)),
            reverse=True,
        )[:120]

        candidates = list(dict.fromkeys(top_2hop + top_art))
        if same_country_only:
            u_ctry = self.node_countries[user_id]
            candidates = [v for v in candidates if self.node_countries[v] == u_ctry]
        candidates = candidates[:180]

        recs = []
        for v in candidates:
            vec, _, shared_art = self.extract_pair_features(user_id, v, discount_direct=False)
            prob = self.predict_lr_proba(vec)
            cn_int = int(vec[0])
            art_cos = vec[9]
            same_c = int(vec[12])
            same_comm = int(vec[13])

            alasan = []
            if cn_int > 0:
                alasan.append(f"{cn_int} mutual friends")
            if shared_art > 0:
                alasan.append(f"{shared_art} artis sama (cos={art_cos:.2f})")
            if same_c == 1:
                alasan.append(f"Negara sama (#{self.node_countries[v]})")
            if same_comm == 1:
                alasan.append("Komunitas Louvain sama")
            if not alasan:
                alasan.append(f"Embedding sim={vec[14]:.2f}")

            recs.append({
                "candidate_id": v,
                "probability": round(prob, 4),
                "country": self.node_countries[v],
                "community": self.node_community[v],
                "degree": self.degrees[v],
                "mutual_friends": cn_int,
                "shared_artists": shared_art,
                "artist_cosine": round(art_cos, 4),
                "same_country": same_c,
                "same_community": same_comm,
                "reason": " • ".join(alasan),
            })

        recs.sort(key=lambda r: r["probability"], reverse=True)
        top_recs = recs[:top_n]

        # Bangun Ego-Graph (maks 16 teman lama + Top-N rekomendasi)
        old_friends = sorted(self.neighbors[user_id])[:16]
        rec_ids = [r["candidate_id"] for r in top_recs]
        ego_ids = [user_id] + old_friends + rec_ids
        ego_set = set(ego_ids)

        nodes = [
            {"id": user_id, "role": "target", "country": self.node_countries[user_id], "degree": self.degrees[user_id]}
        ]
        for fid in old_friends:
            nodes.append({"id": fid, "role": "friend", "country": self.node_countries[fid], "degree": self.degrees[fid]})
        for r in top_recs:
            nodes.append({
                "id": r["candidate_id"],
                "role": "recommended",
                "country": r["country"],
                "degree": r["degree"],
                "probability": r["probability"],
            })

        edges = []
        seen_e = set()
        for nid in ego_ids:
            for nbr in self.neighbors[nid]:
                if nbr in ego_set:
                    e = (min(nid, nbr), max(nid, nbr))
                    if e not in seen_e:
                        seen_e.add(e)
                        edges.append({"source": e[0], "target": e[1], "kind": "existing"})
        for r in top_recs:
            edges.append({"source": user_id, "target": r["candidate_id"], "kind": "predicted", "prob": r["probability"]})

        return {
            "profile": {
                "user_id": user_id,
                "country": self.node_countries[user_id],
                "community": self.node_community[user_id],
                "degree": self.degrees[user_id],
                "num_artists": len(self.artist_sets[user_id]),
                "pagerank": round(self.pagerank[user_id], 6),
            },
            "recommendations": top_recs,
            "ego_graph": {"nodes": nodes, "edges": edges},
        }


@lru_cache(maxsize=1)
def get_engine() -> PurePythonGraphEngine:
    return PurePythonGraphEngine()


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    eng = get_engine()
    return {"status": "ok", "nodes": eng.num_nodes}


@app.get("/api/dashboard")
def get_dashboard() -> Dict[str, Any]:
    eng = get_engine()
    return {
        "summary": eng.data["summary"],
        "country_stats": eng.data["country_stats"],
        "benchmark": eng.data["benchmark"],
        "ablation": eng.data["ablation"],
        "topk": eng.data["topk"],
        "feature_importance": eng.data["feature_importance"],
        "country_slice": eng.data["country_slice"],
    }


@app.get("/api/recommend/{user_id}")
def recommend_friends(
    user_id: int,
    top_n: int = Query(default=10, ge=1, le=20),
    same_country: bool = Query(default=False),
) -> Dict[str, Any]:
    eng = get_engine()
    if user_id < 0 or user_id >= eng.num_nodes:
        raise HTTPException(status_code=404, detail=f"User ID harus di antara 0 dan {eng.num_nodes - 1}")
    return eng.recommend(user_id=user_id, top_n=top_n, same_country_only=same_country)


@app.get("/api/explain")
def explain_pair(
    u: int = Query(..., ge=0),
    v: int = Query(..., ge=0),
) -> Dict[str, Any]:
    eng = get_engine()
    if u >= eng.num_nodes or v >= eng.num_nodes or u == v:
        raise HTTPException(status_code=400, detail="Pilih dua User ID valid yang berbeda.")
    already = v in eng.neighbors[u]
    vec, mutual_friends, shared_art = eng.extract_pair_features(u, v, discount_direct=already)
    prob = eng.predict_lr_proba(vec)
    contributions = eng.explain_lr(vec)
    return {
        "u": u,
        "v": v,
        "already_connected": already,
        "probability": round(prob, 4),
        "mutual_friends_count": len(mutual_friends),
        "mutual_friends_sample": mutual_friends[:20],
        "shared_artists_count": shared_art,
        "u_country": eng.node_countries[u],
        "v_country": eng.node_countries[v],
        "contributions": contributions,
    }


# Dukungan preview lokal langsung melalui `uvicorn api.index:app`
if PUBLIC_DIR.exists():
    @app.get("/")
    def serve_index():
        return FileResponse(PUBLIC_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")
