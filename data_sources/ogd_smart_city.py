
import urllib.request
import os

SMART_CITY_URLS = {
    "surat": "https://smartcities.data.gov.in/sites/default/files/Surat_Traffic.csv",
    "nagpur": "https://smartcities.data.gov.in/sites/default/files/Nagpur_Traffic.csv",
    "vadodara": "https://smartcities.data.gov.in/sites/default/files/Vadodara_Traffic.csv",
    "pune": "https://smartcities.data.gov.in/sites/default/files/Pune_Traffic.csv",
    "varanasi": "https://smartcities.data.gov.in/sites/default/files/Varanasi_Traffic.csv"
}

def download_smart_city(out_folder='indian_raw'):
    if not os.path.exists(out_folder):
        os.makedirs(out_folder)

    for city, url in SMART_CITY_URLS.items():
        try:
            print(f"Downloading Smart City dataset → {city}")
            out = f"{out_folder}/{city}.csv"
            urllib.request.urlretrieve(url, out)
            print(f"✔ Saved {out}")
        except Exception as e:
            print(f"❌ Failed for {city}: {e}")
