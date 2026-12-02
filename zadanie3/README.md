# Detekcja uśmiechu vs neutralnej twarzy (YOLO + emoji)

Projekt wykrywa twarze na obrazie lub wideo, rozpoznaje, czy osoba się uśmiecha, i nakłada na twarz odpowiednie emoji: 😄 albo 😐.

## Potok przetwarzania

```
obraz ──► YOLOv8-face ──► wycięcie twarzy ──► skala szarości + wyrównanie histogramu
          (detekcja)                                │
                                                    ▼
                                    YOLO11n-cls (smile / neutral)
                                                    │
                                                    ▼
                               nałożenie emoji (blending alfa) + ramka/etykieta
```

1. **Detekcja twarzy**: model YOLOv8 wytrenowany na zbiorze WIDER FACE (`arnabdhar/YOLOv8-Face-Detection` z HuggingFace). Jeśli nie da się go pobrać, skrypt używa kaskady Haara.
2. **Klasyfikacja**: `yolo11n-cls` douczony (fine-tuning) na zbiorze SMILEsmileD (ok. 3,7 tys. uśmiechów + tyle samo twarzy neutralnych, 64×64 px). Przed treningiem skrypt używa zapasowo kaskady `haarcascade_smile`.
3. **Reakcja (tryb domyślny)**: twarz jest obrysowana ramką z etykietą, a w prawym dolnym rogu pojawia się obrazek z folderu `reakcje/`, dobrany do miny największej twarzy w kadrze. Obrazki są przypisywane po nazwie pliku: `happy`/`smile`/`usmiech` → uśmiech, `neutral` → neutralna. W wideo mina jest uśredniana z ostatnich 8 klatek, żeby obrazek nie migał.
4. **Emoji (`--tryb emoji`)**: emoji rysowane w OpenCV zakrywają twarz.

## Uruchomienie w GitHub Codespace

1. Na GitHubie: **Code → Codespaces → Create codespace on main**. Konfiguracja `.devcontainer` sama zainstaluje zależności (PyTorch w wersji CPU, ultralytics, OpenCV).
2. W terminalu:

```bash
cd zadanie3
python przygotuj_dane.py          # pobiera SMILEsmileD i dzieli dane na train/val
python trenuj.py --epoki 15       # ok. 5–15 min na CPU, zapisuje modele/smile_cls.pt
python detekcja.py                # test na obrazie demonstracyjnym
```

3. Wyniki trafiają do `wyniki/`: `*_wynik.jpg` (obraz z emoji) i `*_porownanie.png` (oryginał obok wyniku). Pliki otwiera się kliknięciem w eksploratorze VS Code.

### Własne zdjęcia i filmy

Przeciągnij pliki do panelu plików w Codespace (np. do folderu `zdjecia/`), a potem uruchom:

```bash
python detekcja.py --zrodlo zdjecia/            # wszystkie obrazy/filmy z folderu
python detekcja.py --zrodlo zdjecia/film.mp4    # wideo -> wyniki/film_wynik.mp4
python detekcja.py --reakcje inne_obrazki/      # inny folder z obrazkami reakcji
python detekcja.py --tryb emoji                 # emoji zakrywające twarz
python detekcja.py --tryb ramka                 # tylko ramki z etykietą i pewnością
python detekcja.py --emoji-smile a.png --emoji-neutral b.png   # własne emoji PNG
```

> Kamera (`--zrodlo 0`) działa tylko lokalnie, bo Codespace nie ma dostępu do kamery. W Codespace nagraj krótki film telefonem i wgraj go jako plik.

## Uruchomienie lokalnie z kamerą (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
cd zadanie3
..\.venv\Scripts\python detekcja.py --zrodlo 0    # okno na żywo, wyjście klawiszem q
```

Jeśli masz kilka kamer, spróbuj `--zrodlo 1`, `--zrodlo 2` itd. Model `modele/smile_cls.pt` wytrenowany w Codespace możesz pobrać (prawy przycisk → Download) i wrzucić do `zadanie3/modele/`, a wtedy lokalnie też będzie używany.

## Ocena modelu

Po treningu w `runs/smile_cls/` znajdziesz:
- `confusion_matrix.png`: macierz pomyłek smile/neutral,
- `results.png`: krzywe funkcji straty i dokładności,
- dokładność top-1 wypisaną w terminalu.

## Struktura plików

| Plik | Opis |
|------|------|
| `przygotuj_dane.py` | pobranie SMILEsmileD, zrównoważenie klas, podział 80/20 |
| `trenuj.py` | fine-tuning `yolo11n-cls` → `modele/smile_cls.pt` |
| `detekcja.py` | główny potok: detekcja → klasyfikacja → emoji |
| `emoji.py` | rysowanie emoji i nakładanie z przezroczystością |

## Ograniczenia

- SMILEsmileD zawiera głównie twarze frontalne w skali szarości, więc dla twarzy z profilu wyniki są słabsze.
- Klasyfikacja działa na każdej klatce osobno, więc w wideo emoji może czasem „migać”.
