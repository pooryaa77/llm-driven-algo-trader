import mplfinance as mpf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

def save_last50_png(df, out_dir: str, interval: str):
    df_plot=df[["Open","High","Low","Close"]].copy()
    if df_plot.index.tz is not None:
        df_plot.index=df_plot.index.tz_convert("UTC").tz_localize(None)
    fname=os.path.join(out_dir, f"xauusd_{interval}_{len(df_plot)}.png")
    mpf.plot(df_plot.tail(50), type="candle", style="yahoo", volume=False,
             mav=(20,50), figratio=(16,9), figscale=1.2, tight_layout=True,
             savefig=dict(fname=fname, dpi=160, bbox_inches="tight"))
    plt.close("all")
    return fname
