"""BAGIAN 3 - Analisis galat pangkas (truncation error) + grafik pendukung laporan.

Yang dianalisis (kriteria dosen: analisis kesalahan pangkas 30%):
  a) Diferensial: galat Beda Terpusat O(h^2) vs Beda Maju O(h) pada fungsi uji yang turunan eksaknya diketahui.
  b) Integral   : galat Simpson 1/3 dan 3/8 (keduanya O(h^4)) pada fungsi uji yang integral eksaknya diketahui.
  c) Plot galat vs h pada skala log-log, baca kemiringan garis (orde konvergensi).

Jalankan: python bagian3_analisis.py  -> tabel di terminal + hasil/bagian3_galat.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bagian1_diferensial import beda_terpusat   # punya Bagian 1 (sudah jadi)
from bagian2_integral import simpson_13, simpson_38, siapkan_data   # Bagian 2
from common import muat_citra, mask_objek, H_PIKSEL

HASIL = "hasil/"

# Fungsi uji: f(x) = sin(x). Turunan eksak = cos(x). Integral eksak 0..pi = 2.
f = np.sin
f_turunan = np.cos
x0 = 1.0
INTEGRAL_EKSAK = 2.0


def beda_maju(f, x, h):
    return (f(x + h) - f(x)) / h


def beda_pusat_1d(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def orde(h_list, galat):
    """Kemiringan garis log-log galat terhadap h = orde konvergensi empiris."""
    return np.polyfit(np.log(h_list), np.log(galat), 1)[0]


def main():
    h_list = np.array([0.5, 0.25, 0.125, 0.0625, 0.03125])
    eksak = f_turunan(x0)

    # a) Diferensial: beda maju O(h) vs beda terpusat O(h^2)
    galat_maju = np.array([abs(beda_maju(f, x0, h) - eksak) for h in h_list])
    galat_pusat = np.array([abs(beda_pusat_1d(f, x0, h) - eksak) for h in h_list])
    p_maju, p_pusat = orde(h_list, galat_maju), orde(h_list, galat_pusat)
    print("=== a) Diferensial, f(x)=sin(x), x0=1, f'(x0)=cos(1)=%.6f ===" % eksak)
    print(f"{'h':>9} {'galat maju':>12} {'galat pusat':>12} {'rasio maju':>10} {'rasio pusat':>11}")
    for k, h in enumerate(h_list):
        rm = galat_maju[k - 1] / galat_maju[k] if k else float('nan')
        rp = galat_pusat[k - 1] / galat_pusat[k] if k else float('nan')
        print(f"{h:9.5f} {galat_maju[k]:12.4e} {galat_pusat[k]:12.4e} {rm:10.3f} {rp:11.3f}")
    print(f"Orde empiris: beda maju = {p_maju:.4f}, beda terpusat = {p_pusat:.4f}")

    # cek konsistensi dengan fungsi 2D Bagian 1 (beda_terpusat): turunan arah x
    xs = np.arange(0, 3, 0.125)
    gx, _ = beda_terpusat(np.tile(np.sin(xs), (3, 1)), 0.125)
    print("Cek beda_terpusat Bagian 1 di x=1: %.6e" % abs(gx[1, 8] - eksak))

    # pengaruh galat pembulatan jika h terlalu kecil
    print("Pembulatan (beda terpusat, h sangat kecil):")
    for h in [1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
        print(f"  h={h:.0e}  galat={abs(beda_pusat_1d(f, x0, h) - eksak):.3e}")

    # b) Integral: Simpson 1/3 vs 3/8 (keduanya O(h^4))
    n_list = np.array([6, 12, 24, 48])
    hn, g13, g38, I13, I38 = [], [], [], [], []
    for n in n_list:
        x = np.linspace(0, np.pi, n + 1)
        h = x[1] - x[0]
        a, b = simpson_13(f(x), h), simpson_38(f(x), h)
        hn.append(h); I13.append(a); I38.append(b)
        g13.append(abs(a - INTEGRAL_EKSAK)); g38.append(abs(b - INTEGRAL_EKSAK))
    hn, g13, g38 = map(np.array, (hn, g13, g38))
    p13, p38 = orde(hn, g13), orde(hn, g38)
    print("\n=== b) Integral sin(x) dari 0..pi (eksak = 2) ===")
    print(f"{'n':>4} {'h':>9} {'I 1/3':>12} {'galat 1/3':>11} {'I 3/8':>12} {'galat 3/8':>11} {'rasio 3/8:1/3':>13}")
    for k, n in enumerate(n_list):
        print(f"{n:4d} {hn[k]:9.5f} {I13[k]:12.8f} {g13[k]:11.4e} {I38[k]:12.8f} {g38[k]:11.4e} {g38[k]/g13[k]:13.3f}")
    print(f"Orde empiris: Simpson 1/3 = {p13:.4f}, Simpson 3/8 = {p38:.4f}")

    # c) Plot log-log
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].loglog(h_list, galat_maju, "o-", label=f"Beda maju (orde {p_maju:.2f})")
    ax[0].loglog(h_list, galat_pusat, "s-", label=f"Beda terpusat (orde {p_pusat:.2f})")
    ax[0].loglog(h_list, galat_maju[0] * (h_list / h_list[0]), "k:", lw=1, label="referensi $O(h)$")
    ax[0].loglog(h_list, galat_pusat[0] * (h_list / h_list[0]) ** 2, "k--", lw=1, label="referensi $O(h^2)$")
    ax[0].set_xlabel("h"); ax[0].set_ylabel("|galat|"); ax[0].set_title("Diferensial: f'(1), f = sin x")
    ax[0].grid(True, which="both", alpha=.3); ax[0].legend(fontsize=8)
    ax[1].loglog(hn, g13, "o-", label=f"Simpson 1/3 (orde {p13:.2f})")
    ax[1].loglog(hn, g38, "s-", label=f"Simpson 3/8 (orde {p38:.2f})")
    ax[1].loglog(hn, g13[0] * (hn / hn[0]) ** 4, "k--", lw=1, label="referensi $O(h^4)$")
    ax[1].set_xlabel("h = π/n"); ax[1].set_ylabel("|galat|"); ax[1].set_title("Integral: ∫ sin x dx, 0..π")
    ax[1].grid(True, which="both", alpha=.3); ax[1].legend(fontsize=8)
    from matplotlib.ticker import NullLocator
    for a, xt in ((ax[0], h_list), (ax[1], hn)):
        a.xaxis.set_minor_locator(NullLocator())
        a.set_xticks(xt); a.set_xticklabels([f"{v:.4g}" for v in xt])
    fig.tight_layout(); fig.savefig(HASIL + "bagian3_galat.png", dpi=150); plt.close(fig)
    print("\nGrafik disimpan: hasil/bagian3_galat.png")

    # d) Analisis galat pada data citra
    img = muat_citra()
    y, L = siapkan_data()
    hp = H_PIKSEL
    luas_13, luas_38 = simpson_13(L, hp), simpson_38(L, hp)
    luas_piksel = mask_objek(img).sum() * hp ** 2
    print("\n=== d) Data citra ===")
    print(f"Luas Simpson 1/3 = {luas_13:.4f}, selisih = {luas_13 - luas_piksel:+.4f} ({(luas_13 - luas_piksel) / luas_piksel * 100:+.3f}%)")
    print(f"Luas Simpson 3/8 = {luas_38:.4f}, selisih = {luas_38 - luas_piksel:+.4f} ({(luas_38 - luas_piksel) / luas_piksel * 100:+.3f}%)")
    print(f"Hitung piksel    = {luas_piksel:.0f}")

    # sensitivitas ambang segmentasi
    print("Sensitivitas ambang segmentasi (luas piksel / Simpson 3/8):")
    tengah = (img.min() + img.max()) / 2
    for amb in [tengah - 40, tengah - 20, tengah, tengah + 20, tengah + 40]:
        m = mask_objek(img, amb)
        Lm = m.sum(axis=1) * hp
        print(f"  ambang={amb:6.1f}  piksel={m.sum():5d}  S1/3={simpson_13(Lm, hp):8.2f}  S3/8={simpson_38(Lm, hp):8.2f}")

    # luas 'kontinu' acuan: integral sel-rata dari fungsi tepi halus (supersampling)
    ss = 16
    nn = 64
    yy, xx = np.mgrid[0:nn * ss, 0:nn * ss].astype(float) / ss - 0.5 + 0.5 / ss
    e1 = ((xx - 30) / 18) ** 2 + ((yy - 32) / 12) ** 2
    e2 = ((xx - 40) / 10) ** 2 + ((yy - 26) / 14) ** 2
    luas_kontinu = (np.minimum(e1, e2) < 1).sum() / ss ** 2
    print(f"Luas acuan kontinu (supersampling {ss}x) = {luas_kontinu:.2f}")

    # hubungan dengan peta tepi Bagian 1 (ambang tepi 25%)
    from bagian1_diferensial import ekstraksi_tepi
    for frac in [0.10, 0.25, 0.50]:
        *_, tepi, amb = ekstraksi_tepi(img, hp, frac)
        print(f"  ambang tepi {frac:.0%}: {tepi.sum()} piksel tepi")
    *_, tepi, _ = ekstraksi_tepi(img, hp, 0.25)
    print(f"  Rasio piksel tepi (25%) terhadap luas objek: {tepi.sum() / luas_piksel * 100:.1f}%")


if __name__ == "__main__":
    main()
