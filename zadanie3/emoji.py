import cv2
import numpy as np


def narysuj_emoji(rozmiar, usmiech):
    s = max(int(rozmiar), 16)
    skala = 4
    S = s * skala
    img = np.zeros((S, S, 4), dtype=np.uint8)
    c = S // 2
    r = int(S * 0.47)

    zolty = (40, 200, 255, 255)
    obrys = (20, 90, 160, 255)
    ciemny = (40, 40, 60, 255)

    cv2.circle(img, (c, c), r, zolty, -1, cv2.LINE_AA)
    cv2.circle(img, (c, c), r, obrys, max(S // 40, 1), cv2.LINE_AA)

    oko_y = int(S * 0.38)
    oko_dx = int(S * 0.16)
    oko_w, oko_h = int(S * 0.05), int(S * 0.09)
    for x in (c - oko_dx, c + oko_dx):
        cv2.ellipse(img, (x, oko_y), (oko_w, oko_h), 0, 0, 360, ciemny, -1, cv2.LINE_AA)

    grubosc = max(S // 25, 2)
    if usmiech:
        cv2.ellipse(img, (c, int(S * 0.58)), (int(S * 0.26), int(S * 0.18)),
                    0, 0, 180, ciemny, -1, cv2.LINE_AA)

        for x in (c - int(S * 0.30), c + int(S * 0.30)):
            cv2.circle(img, (x, int(S * 0.60)), int(S * 0.06), (90, 130, 255, 255), -1, cv2.LINE_AA)
    else:
        y = int(S * 0.68)
        cv2.line(img, (c - int(S * 0.18), y), (c + int(S * 0.18), y), ciemny, grubosc, cv2.LINE_AA)

    return cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)


def wczytaj_emoji_png(sciezka, rozmiar):
    img = cv2.imread(sciezka, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(sciezka)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return cv2.resize(img, (rozmiar, rozmiar), interpolation=cv2.INTER_AREA)


def naloz(obraz, emoji_bgra, x, y):
    H, W = obraz.shape[:2]
    h, w = emoji_bgra.shape[:2]

    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, W), min(y + h, H)
    if x1 >= x2 or y1 >= y2:
        return obraz

    fragment = emoji_bgra[y1 - y:y2 - y, x1 - x:x2 - x]
    alfa = fragment[:, :, 3:4].astype(np.float32) / 255.0
    tlo = obraz[y1:y2, x1:x2].astype(np.float32)
    obraz[y1:y2, x1:x2] = (alfa * fragment[:, :, :3] + (1 - alfa) * tlo).astype(np.uint8)
    return obraz
