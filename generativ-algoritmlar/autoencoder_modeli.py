"""«Generativ algoritmlar» darsligi, 4-mavzu: tayyor funksiyalar.

Amaliy mashg'ulotda bu faylni yozish yoki yodlash talab qilinmaydi:
undagi funksiyalar nomi bilan chaqiriladi. Fayl ichini ko'rish ixtiyoriy.
Autoencoder so'zni bir nechta sondan iborat qisqa kodga siqadi va
shu koddan so'zni qayta tiklashni o'rganadi.
"""

import csv
import random
import re
import sqlite3

import torch
from torch import nn

__all__ = ["bazadagi_sozlar", "maqollardagi_sozlar", "ajrat",
           "harf_lugati", "raqamla", "autoencoder", "parametrlar_soni",
           "oqit", "tikla", "tiklangan_foiz", "buz", "kod",
           "yaqin_sozlar", "turkum_mosligi", "tasodifiy_sozlar"]

UZUN = 12      # so'z ko'pi bilan 12 harf bo'ladi
BOSH = "_"     # bo'sh joy belgisi: qisqa so'z shu belgi bilan to'ldiriladi
torch.set_num_threads(1)  # natija har bir kompyuterda bir xil bo'lishi uchun


def harflar(soz):
    """So'zni harflarga ajratadi: o', g', sh, ch bitta harf."""
    return re.findall(r"o'|g'|sh|ch|.", soz)


def bazadagi_sozlar(turkum=False):
    """Namunaviy o'quv bazasidagi bosh so'zlar (12 harfgacha).

    turkum=True bo'lsa, (so'z, turkum) juftliklari qaytariladi.
    """
    baza = sqlite3.connect("namuna-baza.db")
    sorov = "SELECT DISTINCT soz, turkum FROM lemma ORDER BY soz"
    juftlar = [q for q in baza.execute(sorov)
               if len(harflar(q[0])) <= UZUN]
    return juftlar if turkum else [s for s, _ in juftlar]


def maqollardagi_sozlar():
    """Maqollar to'plamidagi turli so'zlar (12 harfgacha)."""
    with open("maqollar.csv", encoding="utf-8") as fayl:
        qatorlar = csv.DictReader(fayl)
        matn = " ".join(q["maqol"] for q in qatorlar).lower()
    sozlar = set(re.findall(r"[a-z']+", matn))
    return sorted(s for s in sozlar if len(harflar(s)) <= UZUN)


def ajrat(sozlar, sinov_soni):
    """So'zlarni aralashtirib, (o'quv, sinov) ro'yxatlariga ajratadi."""
    sozlar = list(sozlar)
    random.Random(7).shuffle(sozlar)  # oldingi mavzulardagi bilan bir xil
    return sozlar[sinov_soni:], sozlar[:sinov_soni]


def harf_lugati(sozlar):
    """Har bir harfga raqam beradi: 0 bo'sh joy belgisi."""
    turli = sorted({h for soz in sozlar for h in harflar(soz)})
    return [BOSH] + turli


def raqamla(soz, lugat):
    """So'zni 12 ta raqamga aylantiradi, bo'sh joylar 0 bilan to'ldiriladi."""
    qator = [lugat.index(h) for h in harflar(soz)]
    return qator + [0] * (UZUN - len(qator))


def _soz(qator, lugat):
    """Raqamlar qatorini yana so'zga aylantiradi."""
    return "".join(lugat[i] for i in qator if i > 0)


class Autoencoder(nn.Module):
    """Kodlovchi so'zni qisqa kodga siqadi, dekodlovchi uni qayta tiklaydi."""

    def __init__(self, lugat, kod_hajmi, yashirin):
        super().__init__()
        self.lugat = lugat
        kirish = UZUN * len(lugat)  # har bir o'rin uchun har bir harf
        self.kodlovchi = nn.Sequential(
            nn.Linear(kirish, yashirin), nn.ReLU(),
            nn.Linear(yashirin, kod_hajmi))
        self.dekodlovchi = nn.Sequential(
            nn.Linear(kod_hajmi, yashirin), nn.ReLU(),
            nn.Linear(yashirin, kirish))

    def kodla(self, qatorlar):
        # Har bir harf «bir joyi 1, qolgani 0» bo'lgan ro'yxatga aylanadi
        birlik = nn.functional.one_hot(qatorlar, len(self.lugat))
        return self.kodlovchi(birlik.float().flatten(1))

    def forward(self, qatorlar):
        chiqish = self.dekodlovchi(self.kodla(qatorlar))
        return chiqish.view(-1, UZUN, len(self.lugat))


def autoencoder(lugat, kod_hajmi=16, yashirin=128, urug=1):
    """Kod hajmi `kod_hajmi` bo'lgan autoencoder yasaydi."""
    torch.manual_seed(urug)  # boshlang'ich vaznlar tasodifiy, ammo takrorlanadi
    return Autoencoder(lugat, kod_hajmi, yashirin)


def parametrlar_soni(model):
    """Tarmoqdagi barcha vazn va siljishlar soni."""
    return sum(p.numel() for p in model.parameters())


def buz(soz, lugat, urug=1):
    """So'zga bitta imlo xatosi kiritadi.

    So'zda o' yoki g' bo'lsa, tutuq belgisi tushib qoladi. Aks holda
    tasodifiy bitta harf boshqa harf bilan almashadi.
    """
    tasodif = random.Random(f"{urug}-{soz}")
    qator = harflar(soz)
    tutuqli = [i for i, h in enumerate(qator) if h in ("o'", "g'")]
    if tutuqli:
        i = tasodif.choice(tutuqli)
        qator[i] = qator[i][0]
    else:
        i = tasodif.randrange(len(qator))
        qator[i] = tasodif.choice([h for h in lugat[1:] if h != qator[i]])
    return "".join(qator)


def _qatorlar(sozlar, lugat):
    return torch.tensor([raqamla(s, lugat) for s in sozlar])


def tikla(model, sozlar):
    """Har bir so'zni kodga siqib, koddan qayta tiklaydi."""
    with torch.no_grad():
        chiqish = model(_qatorlar(sozlar, model.lugat))
    return [_soz(q, model.lugat) for q in chiqish.argmax(-1).tolist()]


def tiklangan_foiz(model, sozlar, xatoli=False):
    """So'zlarning necha foizi aynan tiklangani.

    xatoli=True bo'lsa, modelga har bir so'zning imlo xatoli shakli beriladi
    va u to'g'ri shaklni tiklashi kerak.
    """
    kirish = [buz(s, model.lugat) for s in sozlar] if xatoli else sozlar
    natija = tikla(model, kirish)
    togri = sum(t == s for t, s in zip(natija, sozlar))
    return round(100 * togri / len(sozlar))


def oqit(model, oquv, sinov, davrlar=20, xatoli=False, har=5,
         qadam=0.003, guruh=64):
    """Autoencoderni o'qitadi, har `har` davrda natijani chiqaradi.

    Natija: aynan tiklangan so'zlar foizi. har=0 bo'lsa, hech narsa
    chiqarilmaydi.

    xatoli=True bo'lsa, har bir davrda so'zlarga yangi imlo xatolari
    kiritiladi, model esa to'g'ri so'zni tiklashni o'rganadi.
    """
    javob = _qatorlar(oquv, model.lugat)
    # Adam gradient tushishning takomillashgan turi
    optimizator = torch.optim.Adam(model.parameters(), lr=qadam)
    tasodif = torch.Generator().manual_seed(1)
    if har:
        print("davr  o'quv  sinov")
    for davr in range(1, davrlar + 1):
        if xatoli:
            # Kirishga xato kiritiladi, javob esa to'g'ri so'z bo'lib qoladi
            kirish = _qatorlar([buz(s, model.lugat, 100 + davr) for s in oquv],
                               model.lugat)
        else:
            kirish = javob
        tartib = torch.randperm(len(javob), generator=tasodif)
        for i in range(0, len(javob), guruh):
            t = tartib[i:i + guruh]
            # Jarima: har bir o'rinda to'g'ri harfga kam ehtimol berilsa katta
            chiqish = model(kirish[t])
            xato = nn.functional.cross_entropy(
                chiqish.reshape(-1, len(model.lugat)), javob[t].reshape(-1))
            optimizator.zero_grad()
            xato.backward()
            optimizator.step()
        if har and davr % har == 0:
            print(davr, tiklangan_foiz(model, oquv, xatoli),
                  tiklangan_foiz(model, sinov, xatoli))


def kod(model, soz):
    """So'zning yashirin kodi (butun songa yaxlitlangan)."""
    with torch.no_grad():
        k = model.kodla(_qatorlar([soz], model.lugat))[0]
    return [round(x) for x in k.tolist()]


def _kodlar(model, sozlar):
    with torch.no_grad():
        k = model.kodla(_qatorlar(sozlar, model.lugat))
    return nn.functional.normalize(k, dim=1)  # faqat yo'nalish qoladi


def yaqin_sozlar(model, soz, sozlar, soni=5):
    """Yashirin kodi `soz` nikiga eng yaqin bo'lgan so'zlar."""
    boshqa = [s for s in sozlar if s != soz]
    k = _kodlar(model, [soz] + boshqa)
    yaqinlik = (k[1:] @ k[0]).tolist()
    tartib = sorted(range(len(boshqa)), key=lambda i: -yaqinlik[i])
    return [boshqa[i] for i in tartib[:soni]]


def turkum_mosligi(model, juftlar):
    """Har bir so'zning eng yaqin qo'shnisi u bilan bir turkumdami.

    Qaytaradi: (mos kelgan foiz, tasodifiy tanlashdagi foiz).
    """
    sozlar = [s for s, _ in juftlar]
    turkum = [t for _, t in juftlar]
    k = _kodlar(model, sozlar)
    yaqinlik = k @ k.T
    yaqinlik.fill_diagonal_(-2)  # so'z o'zini qo'shni deb olmasin
    qoshni = yaqinlik.argmax(1).tolist()
    mos = sum(turkum[i] == turkum[j] for i, j in enumerate(qoshni))
    # Tasodifiy juftlikda ikki so'zning bir turkumda bo'lish ehtimoli
    n = len(turkum)
    tasodif = sum(turkum.count(t) * (turkum.count(t) - 1)
                  for t in set(turkum)) / (n * (n - 1))
    return round(100 * mos / n), round(100 * tasodif)


def tasodifiy_sozlar(model, soni=6, urug=1):
    """Tasodifiy koddan so'z yasashga urinish."""
    tasodif = torch.Generator().manual_seed(urug)
    birinchi = model.dekodlovchi[0]
    with torch.no_grad():
        k = torch.randn(soni, birinchi.in_features, generator=tasodif)
        chiqish = model.dekodlovchi(k).view(-1, UZUN, len(model.lugat))
    return [_soz(q, model.lugat) for q in chiqish.argmax(-1).tolist()]
