import random
import shutil
import subprocess
from pathlib import Path

KATALOG = Path(__file__).resolve().parent
REPO = KATALOG / "SMILEsmileD"
DANE = KATALOG / "dane"
PROPORCJA_VAL = 0.2
random.seed(42)

if not REPO.exists():
    print("Pobieranie zbioru SMILEsmileD (ok. 40 MB)...")
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/hromi/SMILEsmileD.git", str(REPO)], check=True)

pozytywne = sorted((REPO / "SMILEs" / "positives").rglob("*.jpg"))
negatywne = sorted((REPO / "SMILEs" / "negatives").rglob("*.jpg"))
print(f"Znaleziono: {len(pozytywne)} uśmiechów, {len(negatywne)} twarzy neutralnych")

random.shuffle(negatywne)
negatywne = negatywne[:len(pozytywne)]

if DANE.exists():
    shutil.rmtree(DANE)

for klasa, pliki in (("smile", pozytywne), ("neutral", negatywne)):
    random.shuffle(pliki)
    n_val = int(len(pliki) * PROPORCJA_VAL)
    for podzial, lista in (("val", pliki[:n_val]), ("train", pliki[n_val:])):
        cel = DANE / podzial / klasa
        cel.mkdir(parents=True, exist_ok=True)
        for p in lista:
            shutil.copy(p, cel / p.name)
        print(f"  {podzial}/{klasa}: {len(lista)} obrazów")

print(f"Gotowe -> {DANE}")
