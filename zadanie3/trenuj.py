import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

KATALOG = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--epoki", type=int, default=15)
parser.add_argument("--imgsz", type=int, default=64)
parser.add_argument("--batch", type=int, default=64)
args = parser.parse_args()

dane = KATALOG / "dane"
if not (dane / "train").exists():
    raise SystemExit("Brak danych – najpierw uruchom: python przygotuj_dane.py")

model = YOLO("yolo11n-cls.pt")
model.train(
    data=str(dane),
    epochs=args.epoki,
    imgsz=args.imgsz,
    batch=args.batch,
    device="cpu",
    project=str(KATALOG / "runs"),
    name="smile_cls",
    exist_ok=True,
    fliplr=0.5,
    plots=True,
)

metryki = model.val(data=str(dane), imgsz=args.imgsz, device="cpu")
print(f"Dokładność (top-1) na zbiorze walidacyjnym: {metryki.top1:.3f}")

najlepszy = KATALOG / "runs" / "smile_cls" / "weights" / "best.pt"
(KATALOG / "modele").mkdir(exist_ok=True)
shutil.copy(najlepszy, KATALOG / "modele" / "smile_cls.pt")
print("Zapisano model -> modele/smile_cls.pt")
