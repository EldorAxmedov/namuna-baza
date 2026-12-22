"""«Generativ algoritmlar» darsligi, 1-mavzu: tayyor funksiyalar.

Amaliy mashg'ulotda bu faylni yozish yoki yodlash talab qilinmaydi:
undagi funksiyalar nomi bilan chaqiriladi. Fayl ichini ko'rish ixtiyoriy.
Model o'qitilganda har bir harfdan keyin qaysi harf kelgani sanaladi.
"""

import csv
import math
import random
import re
import sqlite3
from collections import Counter, defaultdict

__all__ = ["bazadagi_sozlar", "maqollardagi_sozlar", "ajrat", "oqit",
           "keyingi_harflar", "hosil_qil", "perplexity", "kochirilgan"]

BOSH, OXIR = "<", ">"  # so'z boshi va oxirining belgisi


def harflar(soz):
    """So'zni harflarga ajratadi: o', g', sh, ch bitta harf."""
    return re.findall(r"o'|g'|sh|ch|.", soz)


def bazadagi_sozlar():
    """Namunaviy o'quv bazasidagi takrorlanmas bosh so'zlar."""
    baza = sqlite3.connect("namuna-baza.db")
    return sorted(q[0] for q in baza.execute("SELECT DISTINCT soz FROM lemma"))


def maqollardagi_sozlar():
    """Maqollar to'plamidagi turli so'zlar."""
    with open("maqollar.csv", encoding="utf-8") as fayl:
        matn = " ".join(q["maqol"] for q in csv.DictReader(fayl)).lower()
    return sorted(set(re.findall(r"[a-z']+", matn)))


def ajrat(sozlar, sinov_soni):
    """So'zlarni aralashtirib, (o'quv, sinov) ro'yxatlariga ajratadi."""
    sozlar = list(sozlar)
    random.Random(7).shuffle(sozlar)  # 7 soni natija har safar bir xil bo'lishi uchun
    return sozlar[sinov_soni:], sozlar[:sinov_soni]


class Model:
    """Model: har bir kontekstdan keyin qaysi harf necha marta kelgan (n = oldingi harflar + 1)."""

    def __init__(self, n):
        self.n = n
        self.sanoq = defaultdict(Counter)

    def kontekst(self, qator):
        """Oxirgi n-1 ta harf."""
        return tuple(qator[len(qator) - self.n + 1:])


def oqit(sozlar, oldingi):
    """Modelni o'qitadi: har bir harfdan oldingi `oldingi` ta harfga qarab sanaydi."""
    n = oldingi + 1
    model = Model(n)
    for soz in sozlar:
        qator = [BOSH] * (n - 1)
        for harf in harflar(soz) + [OXIR]:
            model.sanoq[model.kontekst(qator)][harf] += 1
            qator.append(harf)
    return model


def keyingi_harflar(model, boshi, soni=4):
    """`boshi` dan keyin eng ko'p keladigan harflar va necha marta kelgani."""
    qator = [BOSH] * (model.n - 1) + harflar(boshi)
    sanoq = model.sanoq[model.kontekst(qator)]
    return [("so'z oxiri" if h == OXIR else h, s)
            for h, s in sanoq.most_common(soni)]


def hosil_qil(model, soni, urug=1):
    """Modeldan `soni` ta yangi so'z hosil qiladi."""
    tasodif = random.Random(urug)
    natija = []
    for _ in range(soni):
        qator = [BOSH] * (model.n - 1)
        while len(qator) < 30:
            sanoq = model.sanoq[model.kontekst(qator)]
            # Ko'p uchragan harfning tanlanish ehtimoli katta
            harf = tasodif.choices(list(sanoq), list(sanoq.values()))[0]
            if harf == OXIR:
                break
            qator.append(harf)
        natija.append("".join(qator[model.n - 1:]))
    return natija


def perplexity(model, sozlar, k=0.1):
    """Model har bir qadamda o'rtacha nechta variant orasida ikkilanadi."""
    turli = {h for s in model.sanoq.values() for h in s} | {OXIR}
    turli |= {h for soz in sozlar for h in harflar(soz)}
    yigindi, qadam = 0, 0
    for soz in sozlar:
        qator = [BOSH] * (model.n - 1)
        for harf in harflar(soz) + [OXIR]:
            sanoq = model.sanoq.get(model.kontekst(qator), Counter())
            # Sanoqqa k qo'shiladi: ko'rilmagan birikma ehtimoli nol bo'lmaydi
            p = (sanoq[harf] + k) / (sum(sanoq.values()) + k * len(turli))
            yigindi += math.log(p)
            qadam += 1
            qator.append(harf)
    return round(math.exp(-yigindi / qadam))  # butun songa yaxlitlanadi


def kochirilgan(model, oquv):
    """Hosil qilingan 1000 ta so'zning necha foizi o'quv so'zlaridan aynan olingan."""
    oquv = set(oquv)
    return round(sum(s in oquv for s in hosil_qil(model, 1000)) / 10)
