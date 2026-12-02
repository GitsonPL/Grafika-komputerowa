import argparse
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

from emoji import naloz, narysuj_emoji, wczytaj_emoji_png

KATALOG = Path(__file__).resolve().parent
WYNIKI = KATALOG / "wyniki"
DEMO_URL = "https://ultralytics.com/images/zidane.jpg"
ROZSZ_OBRAZOW = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROZSZ_WIDEO = {".mp4", ".avi", ".mov", ".mkv"}
SLOWA_KLUCZOWE = {
    "smile": ("happy", "smile", "usmiech", "radosc", "wesol"),
    "neutral": ("neutral", "neutralna", "obojet"),
}
HISTORIA_KLATEK = 8


def wczytaj_reakcje(folder):
    reakcje = {}
    folder = Path(folder)
    if folder.is_dir():
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in ROZSZ_OBRAZOW:
                continue
            nazwa = f.stem.lower()
            for klasa, slowa in SLOWA_KLUCZOWE.items():
                if klasa not in reakcje and any(s in nazwa for s in slowa):
                    img = cv2.imread(str(f))
                    if img is not None:
                        reakcje[klasa] = img
                        print(f"Reakcja '{klasa}': {f.name}")
    brak = {"smile", "neutral"} - reakcje.keys()
    if brak:
        print(f"Uwaga: brak obrazków reakcji dla {sorted(brak)} w {folder}")
    return reakcje


def wstaw_reakcje(obraz, reakcja, skala=0.35, margines=10, ramka=3):
    H, W = obraz.shape[:2]
    h = int(H * skala)
    w = int(reakcja.shape[1] * h / reakcja.shape[0])
    mini = cv2.resize(reakcja, (w, h), interpolation=cv2.INTER_AREA)
    mini = cv2.copyMakeBorder(mini, ramka, ramka, ramka, ramka, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    mh, mw = mini.shape[:2]
    y, x = H - mh - margines, W - mw - margines
    if x < 0 or y < 0:
        return obraz
    obraz[y:y + mh, x:x + mw] = mini
    return obraz


def zaladuj_detektor_twarzy():
    try:
        from huggingface_hub import hf_hub_download
        sciezka = hf_hub_download("arnabdhar/YOLOv8-Face-Detection", "model.pt")
        print("Detektor twarzy: YOLOv8-face")
        return "yolo", YOLO(sciezka)
    except Exception as e:
        print(f"Nie udało się pobrać YOLOv8-face ({e}). Używam kaskady Haara.")
        return "haar", cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def zaladuj_klasyfikator():
    sciezka = KATALOG / "modele" / "smile_cls.pt"
    if sciezka.exists():
        print("Klasyfikator uśmiechu: YOLO-cls (modele/smile_cls.pt)")
        return "yolo", YOLO(str(sciezka))
    print("Brak modele/smile_cls.pt – używam kaskady Haara (uruchom trenuj.py, aby było lepiej).")
    return "haar", cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")


def wykryj_twarze(detektor, obraz, prog):
    rodzaj, model = detektor
    if rodzaj == "yolo":
        wynik = model.predict(obraz, conf=prog, verbose=False)[0]
        return [(*map(int, b.xyxy[0].tolist()), float(b.conf)) for b in wynik.boxes]
    szary = cv2.cvtColor(obraz, cv2.COLOR_BGR2GRAY)
    twarze = model.detectMultiScale(szary, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return [(x, y, x + w, y + h, 1.0) for (x, y, w, h) in twarze]


def przygotuj_wycinek(obraz, x1, y1, x2, y2):
    H, W = obraz.shape[:2]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    wycinek = obraz[y1:y2, x1:x2]
    if wycinek.size == 0:
        return None
    szary = cv2.cvtColor(wycinek, cv2.COLOR_BGR2GRAY)
    szary = cv2.equalizeHist(szary)
    return cv2.cvtColor(szary, cv2.COLOR_GRAY2BGR)


def klasyfikuj(klasyfikator, wycinki):
    rodzaj, model = klasyfikator
    if not wycinki:
        return []
    if rodzaj == "yolo":
        wyniki = model.predict(wycinki, imgsz=64, verbose=False)
        out = []
        for r in wyniki:
            nazwa = r.names[r.probs.top1]
            out.append((nazwa == "smile", float(r.probs.top1conf)))
        return out

    out = []
    for w in wycinki:
        szary = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY)
        szary = cv2.resize(szary, (200, int(200 * szary.shape[0] / szary.shape[1])))
        dol = szary[szary.shape[0] // 2:]
        usmiechy = model.detectMultiScale(dol, scaleFactor=1.7, minNeighbors=22, minSize=(25, 25))
        out.append((len(usmiechy) > 0, 1.0))
    return out


def przetworz_klatke(obraz, detektor, klasyfikator, args, emoji_png):
    wynik = obraz.copy()
    twarze = wykryj_twarze(detektor, obraz, args.prog)

    wycinki, ramki = [], []
    for (x1, y1, x2, y2, _) in twarze:
        w = przygotuj_wycinek(obraz, x1, y1, x2, y2)
        if w is not None:
            wycinki.append(w)
            ramki.append((x1, y1, x2, y2))

    statystyki = {"smile": 0, "neutral": 0}
    glowna, najwieksze_pole = None, 0
    for (x1, y1, x2, y2), (usmiech, pewnosc) in zip(ramki, klasyfikuj(klasyfikator, wycinki)):
        statystyki["smile" if usmiech else "neutral"] += 1
        pole = (x2 - x1) * (y2 - y1)
        if pole > najwieksze_pole:
            glowna, najwieksze_pole = usmiech, pole
        kolor = (0, 200, 0) if usmiech else (200, 160, 0)
        etykieta = f"{'usmiech' if usmiech else 'neutralna'} {pewnosc:.2f}"

        if args.tryb in ("emoji", "oba"):
            bok = int(max(x2 - x1, y2 - y1) * 1.15)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if emoji_png:
                e = wczytaj_emoji_png(emoji_png["smile" if usmiech else "neutral"], bok)
            else:
                e = narysuj_emoji(bok, usmiech)
            naloz(wynik, e, cx - bok // 2, cy - bok // 2)

        if args.tryb in ("ramka", "oba", "reakcja"):
            cv2.rectangle(wynik, (x1, y1), (x2, y2), kolor, 2)
            (tw, th), _ = cv2.getTextSize(etykieta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(wynik, (x1, y1 - th - 8), (x1 + tw + 4, y1), kolor, -1)
            cv2.putText(wynik, etykieta, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return wynik, statystyki, glowna


def dodaj_reakcje(wynik, args, usmiech):
    if args.tryb != "reakcja" or usmiech is None:
        return wynik
    obrazek = args.reakcje.get("smile" if usmiech else "neutral")
    if obrazek is not None:
        wstaw_reakcje(wynik, obrazek)
    return wynik


def wczytaj_z_url(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as odp:
        arr = np.asarray(bytearray(odp.read()), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def zapisz_porownanie(oryginal, wynik, nazwa, stat):
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(oryginal, cv2.COLOR_BGR2RGB))
    plt.title("Oryginał")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(wynik, cv2.COLOR_BGR2RGB))
    plt.title(f"Wynik: uśmiech={stat['smile']}, neutralna={stat['neutral']}")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(WYNIKI / f"{nazwa}_porownanie.png", dpi=100)
    plt.close()


def obsluz_obraz(obraz, nazwa, *modele):
    wynik, stat, glowna = przetworz_klatke(obraz, *modele)
    dodaj_reakcje(wynik, modele[2], glowna)
    cv2.imwrite(str(WYNIKI / f"{nazwa}_wynik.jpg"), wynik)
    zapisz_porownanie(obraz, wynik, nazwa, stat)
    print(f"[{nazwa}] uśmiech: {stat['smile']}, neutralna: {stat['neutral']} -> wyniki/{nazwa}_wynik.jpg")


def obsluz_wideo(zrodlo, nazwa, *modele):
    kamera = isinstance(zrodlo, int)
    cap = cv2.VideoCapture(zrodlo)
    if not cap.isOpened():
        raise SystemExit(f"Nie można otworzyć źródła: {zrodlo}")

    zapis = None
    if not kamera:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sciezka = WYNIKI / f"{nazwa}_wynik.mp4"
        zapis = cv2.VideoWriter(str(sciezka), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    suma = {"smile": 0, "neutral": 0}
    historia = deque(maxlen=HISTORIA_KLATEK)
    n = 0
    while True:
        ok, klatka = cap.read()
        if not ok:
            break
        wynik, stat, glowna = przetworz_klatke(klatka, *modele)
        historia.append(glowna)
        znane = [v for v in historia if v is not None]
        wygladzona = (sum(znane) > len(znane) / 2) if znane else None
        dodaj_reakcje(wynik, modele[2], wygladzona)
        for k in suma:
            suma[k] += stat[k]
        n += 1
        if kamera:
            cv2.imshow("Detekcja usmiechu (q = wyjscie)", wynik)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            zapis.write(wynik)
            if n % 30 == 0:
                print(f"  klatka {n}...")

    cap.release()
    if zapis:
        zapis.release()
        print(f"[{nazwa}] {n} klatek, wykrycia uśmiech/neutralna: {suma['smile']}/{suma['neutral']}"
              f" -> wyniki/{nazwa}_wynik.mp4")
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Detekcja uśmiechu vs neutralnej twarzy (YOLO + emoji)")
    parser.add_argument("--zrodlo", default=DEMO_URL,
                        help="plik obrazu/wideo, folder, URL obrazu lub numer kamery (np. 0)")
    parser.add_argument("--tryb", choices=["reakcja", "emoji", "ramka", "oba"], default="reakcja",
                        help="reakcja = ramka + obrazek w rogu; emoji = emoji na twarzy; oba = emoji + ramka")
    parser.add_argument("--reakcje", default=str(KATALOG / "reakcje"),
                        help="folder z obrazkami reakcji (nazwy plików opisują emocję)")
    parser.add_argument("--prog", type=float, default=0.4, help="próg pewności detekcji twarzy")
    parser.add_argument("--emoji-smile", help="własny PNG dla uśmiechu (opcjonalnie)")
    parser.add_argument("--emoji-neutral", help="własny PNG dla twarzy neutralnej (opcjonalnie)")
    args = parser.parse_args()

    WYNIKI.mkdir(exist_ok=True)
    args.reakcje = wczytaj_reakcje(args.reakcje) if args.tryb == "reakcja" else {}
    emoji_png = None
    if args.emoji_smile and args.emoji_neutral:
        emoji_png = {"smile": args.emoji_smile, "neutral": args.emoji_neutral}

    modele = (zaladuj_detektor_twarzy(), zaladuj_klasyfikator(), args, emoji_png)
    zrodlo = args.zrodlo

    if zrodlo.isdigit():
        obsluz_wideo(int(zrodlo), "kamera", *modele)
    elif zrodlo.startswith("http"):
        obsluz_obraz(wczytaj_z_url(zrodlo), Path(zrodlo).stem, *modele)
    else:
        p = Path(zrodlo)
        pliki = sorted(f for f in p.iterdir() if f.suffix.lower() in ROZSZ_OBRAZOW | ROZSZ_WIDEO) \
            if p.is_dir() else [p]
        for f in pliki:
            if f.suffix.lower() in ROZSZ_WIDEO:
                obsluz_wideo(str(f), f.stem, *modele)
            else:
                obraz = cv2.imread(str(f))
                if obraz is None:
                    print(f"Pominięto (nie można wczytać): {f}")
                    continue
                obsluz_obraz(obraz, f.stem, *modele)


if __name__ == "__main__":
    main()
