"""«Generativ algoritmlar» darsligi, 2-mavzu: tayyor funksiyalar.

Amaliy mashg'ulotda bu faylni yozish yoki yodlash talab qilinmaydi:
undagi funksiyalar nomi bilan chaqiriladi. Fayl ichini ko'rish ixtiyoriy.
So'z uzunliklariga bitta normal taqsimot va ikki guruhli aralashma
(Gauss aralashmasi) moslanadi, guruhlar EM algoritmi bilan topiladi.
"""

import math
import random
import re
import sqlite3
from collections import Counter

__all__ = ["bazadagi_sozlar", "bazadagi_fellar", "uzunlik", "sanoq",
           "normal_model", "em", "solishtir", "farq", "ikkinchi_guruh",
           "mos_kelgani", "hosil_qil", "ulushlar", "sinash"]


def _baza():
    baza = sqlite3.connect("namuna-baza.db")
    return baza.execute("SELECT DISTINCT soz, turkum FROM lemma").fetchall()


def bazadagi_sozlar():
    """Namunaviy o'quv bazasidagi takrorlanmas bosh so'zlar."""
    return sorted({soz for soz, _ in _baza()})


def bazadagi_fellar():
    """Bazada fe'l deb belgilangan so'zlar to'plami."""
    return {soz for soz, turkum in _baza() if turkum == "fe'l"}


def uzunlik(soz):
    """So'zdagi harflar soni: o', g', sh, ch bitta harf."""
    return len(re.findall(r"o'|g'|sh|ch|.", soz))


def sanoq(x):
    """Har bir uzunlikdagi so'zlar soni: (uzunlik, soni) ro'yxati."""
    c = Counter(x)
    return [(k, c[k]) for k in range(1, max(x) + 1)]


# --- Normal taqsimot va aralashma ---

def _zichlik(v, m, s):
    """Normal taqsimot egri chizig'ining v nuqtadagi balandligi."""
    return math.exp(-(v - m) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))


def _ostida(v, m, s):
    """Normal taqsimotda v dan kichik qiymat chiqish ulushi."""
    return (1 + math.erf((v - m) / (s * math.sqrt(2)))) / 2


class Model:
    """Bir yoki bir necha guruh: har biri (ulush, o'rtacha, yoyilish)."""

    def __init__(self, guruhlar):
        self.guruhlar = sorted(guruhlar, key=lambda g: g[1])

    def zichlik(self, v):
        return sum(w * _zichlik(v, m, s) for w, m, s in self.guruhlar)

    def ulush(self, k):
        """k harfli so'z chiqish ulushi: egri chiziq ostidagi yuza."""
        return sum(w * (_ostida(k + .5, m, s) - _ostida(k - .5, m, s))
                   for w, m, s in self.guruhlar)

    def qisqa_ulush(self):
        """Uzunligi 1 harfdan kam (0 yoki manfiy) qiymat ulushi."""
        return sum(w * _ostida(.5, m, s) for w, m, s in self.guruhlar)

    def __str__(self):
        if len(self.guruhlar) == 1:
            _, m, s = self.guruhlar[0]
            return f"o'rtacha {round(m)}, yoyilish {round(s)}"
        return "markazlar " + " va ".join(
            str(round(m)) for _, m, _ in self.guruhlar)


def normal_model(x):
    """Bitta normal taqsimot: o'rtacha va yoyilish ma'lumotdan topiladi."""
    m = sum(x) / len(x)
    s = math.sqrt(sum((v - m) ** 2 for v in x) / len(x))
    return Model([(1, m, s)])


def em(x, markazlar=(3, 12), qadamlar=60):
    """Ikki guruhli aralashma: EM algoritmi berilgan marta takrorlanadi."""
    guruhlar = [(1 / len(markazlar), m, 2) for m in markazlar]
    for _ in range(qadamlar):
        model = Model(guruhlar)
        yangi = []
        for w, m, s in guruhlar:
            # E-qadam: har bir qiymatning shu guruhga tegishlilik ulushi
            g = [w * _zichlik(v, m, s) / model.zichlik(v) for v in x]
            # M-qadam: ulushlar bilan guruhning yangi sonlari
            n = sum(g)
            m = sum(a * v for a, v in zip(g, x)) / n
            d = sum(a * (v - m) ** 2 for a, v in zip(g, x)) / n
            yangi.append((n / len(x), m, math.sqrt(d)))
        guruhlar = yangi
    return Model(guruhlar)


def solishtir(model, x, uzunliklar=(3, 5, 7, 9, 11, 13)):
    """Bazadagi va model kutgan so'zlar sonini yonma-yon chiqaradi."""
    c = Counter(x)
    print("uzunlik  bazada  model kutgan")
    print("1 dan kam", 0, round(len(x) * model.qisqa_ulush()))
    for k in uzunliklar:
        print(k, c[k], round(len(x) * model.ulush(k)))


def farq(model, x):
    """Bazadagi va model kutgan sonlar farqining yig'indisi (so'z)."""
    c = Counter(x)
    jami = len(x) * model.qisqa_ulush()
    for k in range(1, max(x) + 6):
        jami += abs(c[k] - len(x) * model.ulush(k))
    return round(jami)


def ikkinchi_guruh(model, sozlar):
    """Yarmidan ko'p ulush bilan uzun so'zlar guruhiga tushgan so'zlar."""
    w, m, s = model.guruhlar[-1]
    return {soz for soz in sozlar
            if w * _zichlik(uzunlik(soz), m, s)
            > model.zichlik(uzunlik(soz)) / 2}


def mos_kelgani(guruh, fellar, sozlar):
    """Guruh turkumga mos kelgan so'zlar soni: guruhdagi fe'llar va
    guruhdan tashqaridagi boshqa turkum so'zlari birga sanaladi."""
    return sum((soz in guruh) == (soz in fellar) for soz in sozlar)


def hosil_qil(model, soni, urug=1):
    """Modeldan yangi uzunliklar: avval guruh, so'ng shu guruhdan qiymat."""
    tasodif = random.Random(urug)  # urug' natija har safar bir xil bo'lishi uchun
    vaznlar = [g[0] for g in model.guruhlar]
    natija = []
    for _ in range(soni):
        _, m, s = tasodif.choices(model.guruhlar, vaznlar)[0]
        natija.append(round(tasodif.gauss(m, s)))
    return natija


def ulushlar(qiymatlar):
    """2 dan qisqa, 3-5 harfli va 9 harfdan uzunlar ulushi (foiz)."""
    n = len(qiymatlar)
    return (round(100 * sum(v < 2 for v in qiymatlar) / n),
            round(100 * sum(3 <= v <= 5 for v in qiymatlar) / n),
            round(100 * sum(v >= 9 for v in qiymatlar) / n))


def _baho(model, sinov):
    """Sinov qiymatlarida o'rtacha ortiqcha savol (bit): kichigi yaxshi."""
    return -sum(math.log2(model.zichlik(v)) for v in sinov) / len(sinov)


def sinash(x, marta=100, sinov_soni=44):
    """Qiymatlar har safar boshqacha aralashtirilib, o'quv va sinovga
    ajratiladi. Har bir model qancha marta yaxshiroq chiqqani sanaladi."""
    natija = {"aralashma yaxshiroq": 0, "normal yaxshiroq": 0,
              "sanoq modeli nol bergan": 0}
    for urug in range(marta):
        aralash = list(x)
        random.Random(urug).shuffle(aralash)
        sinov, oquv = aralash[:sinov_soni], aralash[sinov_soni:]
        normal, aralashma = normal_model(oquv), em(oquv)
        if _baho(aralashma, sinov) < _baho(normal, sinov):
            natija["aralashma yaxshiroq"] += 1
        else:
            natija["normal yaxshiroq"] += 1
        # Sinovda o'quv qismida uchramagan uzunlik bo'lsa, sanoqqa
        # tayangan model unga nol ehtimol beradi
        if set(sinov) - set(oquv):
            natija["sanoq modeli nol bergan"] += 1
    return natija
