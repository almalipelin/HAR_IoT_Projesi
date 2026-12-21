HOST = "127.0.0.1"
PORT = 5000

BASE_URL = f"http://{HOST}:{PORT}"
TAHMIN_URL = f"{BASE_URL}/tahmin"
OZET_URL = f"{BASE_URL}/ozet"
SIFIRLA_URL = f"{BASE_URL}/sifirla"

MODEL_PATH = "har_model.pkl"
TEST_CSV_PATH = "test.csv"

DISLANAN_SUTUNLAR = {"subject", "Activity"}

# Hareketsizlik uyarı kuralı
HAREKETSIZ_SINIFLAR = {"SITTING", "LAYING"}
HAREKETSIZ_ESIGI = 5

# Sensör varsayılanları
DEFAULT_PAKET_SAYISI = 60
DEFAULT_ARALIK = 0.4
DEFAULT_KIYASLA_ARALIK = 0.02
REQUEST_TIMEOUT = 5
