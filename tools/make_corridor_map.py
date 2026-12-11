"""Slide figure: corridor over InSAR vertical velocity with sinking-ground flags -> results/figures/corridor_map.png.
Usage: python tools/make_corridor_map.py  (needs data/processed/insar_velocity_F38502.npz)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, geopandas as gpd, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
z=np.load("data/processed/insar_velocity_F38502.npz"); v=z["v_mm_yr"]; x=z["x"]; y=z["y"]; crs=str(z["crs"])
seg=gpd.read_file("data/processed/corridor_segments.geojson").to_crs(crs)
from src.integrity.rank import hazard, load
df,_=hazard(load(0.20)); seg=seg.merge(df[["segment_id","hazard"]],on="segment_id")
fig=plt.figure(figsize=(12,10),dpi=150); ax=fig.add_axes([0,0,1,1]); fig.patch.set_facecolor("#12212E"); ax.set_facecolor("#12212E")
ext=[x[0],x[-1],y[-1],y[0]]
ax.imshow(np.ma.masked_invalid(v),extent=ext,cmap="RdYlBu",norm=TwoSlopeNorm(0,-150,40),interpolation="nearest",alpha=.95)
cols={"none":"#E9E6DE","no data":"#8B97A3","sinking":"#DCB3FF","fast":"#B44CFF"}
for k in ["no data","none","sinking","fast"]:
    s=seg[seg.hazard==k]
    if len(s): s.plot(ax=ax,color="#0B141C",linewidth=7 if k in("fast","sinking") else 4.5); s.plot(ax=ax,color=cols[k],linewidth=5 if k in("fast","sinking") else 2.6)
b=seg.total_bounds; pad=8000; ax.set_xlim(b[0]-pad,b[2]+pad); ax.set_ylim(b[1]-pad,b[3]+pad); ax.set_aspect("equal"); ax.axis("off")
fig.savefig("results/figures/corridor_map.png",facecolor=fig.get_facecolor())
