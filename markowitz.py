import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from tefas import Crawler
import yfinance as yf


class Markowitz:

    def __init__(self, start_date, end_date, deval=0.20):
        self.start_date = start_date
        self.end_date = end_date
        self.deval = deval
        self.trading_days = 252
        self.tefas = Crawler()

    def tefas_getir(self, fon_kodu):
        df = self.tefas.fetch(
            start=self.start_date,
            end=self.end_date,
            name=fon_kodu,
            columns=["date", "price"],
        )
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")["price"].sort_index()

    def yahoo_getir(self, sembol):
        df = yf.download(
            sembol, start=self.start_date, end=self.end_date, progress=False
        )
        fiyat = df["Close"]
        if isinstance(fiyat, pd.DataFrame):
            fiyat = fiyat.iloc[:, 0]
        fiyat.index = pd.to_datetime(fiyat.index).tz_localize(None)
        return fiyat.sort_index()

    def veri_hazirla(self):
        # 1. Fiyatları tek tabloda topla ve sadece ortak günleri tut
        fiyatlar = pd.DataFrame({
            "BGP": self.tefas_getir("BGP"),
            "AKE": self.tefas_getir("AKE"),
            "AK2": self.tefas_getir("AK2"),
            "SP500": self.yahoo_getir("^GSPC"),
            "BIST100": self.yahoo_getir("XU100.IS"),
        }).dropna()

        # 2. Günlük yüzde getiriler
        getiriler = fiyatlar.pct_change().dropna()

        # 3. S&P 500 (USD) getirisine yıllık devalüasyon ekle (TL'ye çevir)
        gunluk_deval = (1 + self.deval) ** (1 / self.trading_days) - 1
        getiriler["SP500"] = (1 + getiriler["SP500"]) * (1 + gunluk_deval) - 1

        self.getiriler = getiriler
        self.beklenen_getiri = getiriler.mean() * self.trading_days
        self.kovaryans = getiriler.cov() * self.trading_days
        return getiriler

    def portfoy_getirisi(self, agirliklar):
        return float(np.dot(agirliklar, self.beklenen_getiri))

    def portfoy_riski(self, agirliklar):
        return float(
            np.sqrt(np.dot(agirliklar.T, np.dot(self.kovaryans, agirliklar)))
        )

    def optimize_et(self, mod="max_sharpe", risksiz_faiz=None):
        if risksiz_faiz is None:
            risksiz_faiz = self.beklenen_getiri["BGP"]

        n = len(self.beklenen_getiri)
        baslangic = np.array([1 / n] * n)
        sinirlar = tuple((0, 1) for _ in range(n))
        kisitlar = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

        if mod == "min_risk":
            sonuc = minimize(
                self.portfoy_riski,
                baslangic,
                method="SLSQP",
                bounds=sinirlar,
                constraints=kisitlar,
            )
        else:

            def negatif_sharpe(w):
                return -(self.portfoy_getirisi(w) - risksiz_faiz) / self.portfoy_riski(w)

            sonuc = minimize(
                negatif_sharpe,
                baslangic,
                method="SLSQP",
                bounds=sinirlar,
                constraints=kisitlar,
            )

        w = sonuc.x
        dagilim = {
            ad: f"%{oran*100:.1f}"
            for ad, oran in zip(self.beklenen_getiri.index, w)
        }
        return {
            "Mod": mod,
            "Dağılım": dagilim,
            "Beklenen Getiri": f"%{self.portfoy_getirisi(w)*100:.2f}",
            "Yıllık Risk": f"%{self.portfoy_riski(w)*100:.2f}",
        }

    def hedef_risk_optimize(self, hedef_vol):
        n = len(self.beklenen_getiri)
        baslangic = np.array([1 / n] * n)
        sinirlar = tuple((0, 1) for _ in range(n))
        kisitlar = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "ineq", "fun": lambda w: hedef_vol - self.portfoy_riski(w)},
        ]

        sonuc = minimize(
            lambda w: -self.portfoy_getirisi(w),
            baslangic,
            method="SLSQP",
            bounds=sinirlar,
            constraints=kisitlar,
        )
        w = sonuc.x
        return {
            "Hedef Risk": f"%{hedef_vol*100:.0f}",
            "Gerçekleşen Risk": f"%{self.portfoy_riski(w)*100:.2f}",
            "Beklenen Getiri": f"%{self.portfoy_getirisi(w)*100:.2f}",
            **{
                ad: f"%{oran*100:.1f}"
                for ad, oran in zip(self.beklenen_getiri.index, w)
            },
        }

    def risk_tablosu(self, adim_sayisi=6):
        min_sonuc = self.optimize_et(mod="min_risk")
        min_vol = float(min_sonuc["Yıllık Risk"].strip("%")) / 100

        bireysel_vollar = np.sqrt(np.diag(self.kovaryans))
        max_vol = float(np.max(bireysel_vollar))

        seviyeler = np.linspace(min_vol, max_vol, adim_sayisi)
        return pd.DataFrame([self.hedef_risk_optimize(vol) for vol in seviyeler])

    def grafik_ciz(self, portfoy_sayisi=3000, risksiz_faiz=None):
        if risksiz_faiz is None:
            risksiz_faiz = self.beklenen_getiri["BGP"]

        n = len(self.beklenen_getiri)
        getiriler, riskler, sharpelar = [], [], []

        for _ in range(portfoy_sayisi):
            w = np.random.random(n)
            w /= np.sum(w)
            r = self.portfoy_getirisi(w)
            v = self.portfoy_riski(w)
            getiriler.append(r)
            riskler.append(v)
            sharpelar.append((r - risksiz_faiz) / v)

        min_r = self.optimize_et(mod="min_risk")
        max_s = self.optimize_et(mod="max_sharpe", risksiz_faiz=risksiz_faiz)

        plt.figure(figsize=(10, 6))
        sc = plt.scatter(riskler, getiriler, c=sharpelar, cmap="viridis", alpha=0.5, s=12)
        plt.colorbar(sc, label="Sharpe Oranı")

        plt.scatter(
            float(min_r["Yıllık Risk"].strip("%")) / 100,
            float(min_r["Beklenen Getiri"].strip("%")) / 100,
            color="red",
            marker="*",
            s=250,
            label="Min Risk",
        )
        plt.scatter(
            float(max_s["Yıllık Risk"].strip("%")) / 100,
            float(max_s["Beklenen Getiri"].strip("%")) / 100,
            color="blue",
            marker="*",
            s=250,
            label="Max Sharpe",
        )

        plt.title("Markowitz Etkin Sınır (252 İşlem Günü, TL)")
        plt.xlabel("Yıllık Risk (Volatilite)")
        plt.ylabel("Beklenen Yıllık Getiri")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()



model = Markowitz("2025-01-01", "2025-12-01", deval=0.20)
model.veri_hazirla()

print("--- En Düşük Riskli Portföy ---")
print(model.optimize_et(mod="min_risk"))

print("\n--- En İyi Getiri/Risk (Max Sharpe) ---")
print(model.optimize_et(mod="max_sharpe"))

print("\n--- Risk Seviyelerine Göre Dağılım Tablosu ---")
print(model.risk_tablosu().to_string(index=False))

model.grafik_ciz()