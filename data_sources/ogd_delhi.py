
import urllib.request
import os

DELHI_URLS = {
    "delhi_accidents": "https://data.gov.in/sites/default/files/Delhi_Accidents.csv",
    "delhi_congestion": "https://data.gov.in/sites/default/files/Delhi_Congestion.csv"
}

def download_delhi(out_folder='indian_raw'):
    if not os.path.exists(out_folder):
        os.makedirs(out_folder)

    for label, url in DELHI_URLS.items():
        try:
            print(f"Downloading Delhi dataset → {label}")
            out = f"{out_folder}/{label}.csv"
            urllib.request.urlretrieve(url, out)
            print(f"✔ Saved {out}")
        except Exception as e:
            print(f"❌ Failed for {label}: {e}")
