"""«Generativ algoritmlar» darsligi, 3-mavzu: tayyor funksiyalar.

Amaliy mashg'ulotda bu faylni yozish yoki yodlash talab qilinmaydi:
undagi funksiyalar nomi bilan chaqiriladi. Fayl ichini ko'rish ixtiyoriy.
Model PyTorch kutubxonasida quriladi va oldingi harflarga qarab keyingi
harfni taxmin qilishni o'rganadi.
"""

import csv
import math
import random
import re
import sqlite3

import torch
from torch import nn

__all__ = ["bazadagi_sozlar", "maqollardagi_sozlar", "ajrat",
           "harf_lugati", "raqamla", "tarmoq", "rekurrent",
           "parametrlar_soni", "oqit", "perplexity", "keyingi_harflar",
           "hosil_qil", "kochirilgan"]

BOSH, OXIR = "<", ">"  # so'z boshi va oxirining belgisi
torch.set_num_threads(1)  # natija har bir kompyuterda bir xil bo'lishi uchun


def harflar(soz):
    """So'zni harflarga ajratadi: o', g', sh, ch bitta harf."""
    return re.findall(r"o'|g'|sh|ch|.", soz)


def bazadagi_sozlar():
    """Namunaviy o'quv bazasidagi takrorlanmas bosh so'zlar."""
    baza = sqlite3.connect("namuna-baza.db")
    sorov = "SELECT DISTINCT soz FROM lemma"
    return sorted(q[0] for q in baza.execute(sorov))


def maqollardagi_sozlar():
    """Maqollar to'plamidagi turli so'zlar."""
    with open("maqollar.csv", encoding="utf-8") as fayl:
        qatorlar = csv.DictReader(fayl)
        matn = " ".join(q["maqol"] for q in qatorlar).lower()
    return sorted(set(re.findall(r"[a-z']+", matn)))


def ajrat(sozlar, sinov_soni):
    """So'zlarni aralashtirib, (o'quv, sinov) ro'yxatlariga ajratadi."""
    sozlar = list(sozlar)
    random.Random(7).shuffle(sozlar)  # 1-mavzudagi bilan bir xil bo'linish
    return sozlar[sinov_soni:], sozlar[:sinov_soni]


def harf_lugati(sozlar):
    """Har bir harfga raqam beradi: 0 so'z boshi, 1 so'z oxiri."""
    turli = sorted({h for soz in sozlar for h in harflar(soz)})
    return [BOSH, OXIR] + turli


def raqamla(soz, lugat):
    """So'zni raqamlar ro'yxatiga aylantiradi (tarmoq faqat son ko'radi)."""
    return [lugat.index(h) for h in harflar(soz)]


class Tarmoq(nn.Module):
    """Oldingi bir nechta harfga qaraydigan oddiy (to'liq bog'langan) tarmoq."""

    def __init__(self, lugat, oldingi, yashirin):
        super().__init__()
        self.lugat, self.oldingi = lugat, oldingi
        # Har bir harf 8 ta sondan iborat ro'yxat bilan ifodalanadi
        self.qatlamlar = nn.Sequential(
            nn.Embedding(len(lugat), 8),
            nn.Flatten(),
            nn.Linear(oldingi * 8, yashirin),
            nn.ReLU(),
            nn.Linear(yashirin, len(lugat)))

    def forward(self, kontekst):
        return self.qatlamlar(kontekst)

    def misollar(self, sozlar):
        """Har bir harf uchun (oldingi harflar, shu harf) juftligi."""
        kirish, javob = [], []
        for soz in sozlar:
            qator = [0] * self.oldingi + raqamla(soz, self.lugat) + [1]
            for i in range(self.oldingi, len(qator)):
                kirish.append(qator[i - self.oldingi:i])
                javob.append(qator[i])
        return torch.tensor(kirish), torch.tensor(javob)

    def keyingi(self, qator):
        """Oldingi harflarga qarab keyingi harf ehtimollari."""
        kontekst = ([0] * self.oldingi + qator)[-self.oldingi:]
        chiqish = self(torch.tensor([kontekst]))
        return torch.softmax(chiqish[0], dim=0)


class Rekurrent(nn.Module):
    """Xotirasi bor rekurrent tarmoq: so'zni harfma-harf o'qiydi."""

    def __init__(self, lugat, yashirin):
        super().__init__()
        self.lugat = lugat
        self.harf = nn.Embedding(len(lugat), 8)
        self.xotira = nn.RNN(8, yashirin, batch_first=True)
        self.chiqish = nn.Linear(yashirin, len(lugat))

    def forward(self, kirish):
        holat, _ = self.xotira(self.harf(kirish))
        return self.chiqish(holat)

    def misollar(self, sozlar):
        """So'zlar bir xil uzunlikka keltiriladi, ortiqcha joy -1."""
        qatorlar = [[0] + raqamla(s, self.lugat) + [1] for s in sozlar]
        uzun = max(len(q) for q in qatorlar)
        kirish = [q[:-1] + [0] * (uzun - len(q)) for q in qatorlar]
        javob = [q[1:] + [-1] * (uzun - len(q)) for q in qatorlar]
        return torch.tensor(kirish), torch.tensor(javob)

    def keyingi(self, qator):
        chiqish = self(torch.tensor([[0] + qator]))
        return torch.softmax(chiqish[0, -1], dim=0)


def tarmoq(lugat, oldingi=3, yashirin=64, urug=1):
    """Oldingi `oldingi` ta harfga qaraydigan tarmoq yasaydi."""
    torch.manual_seed(urug)  # boshlang'ich vaznlar tasodifiy, ammo takrorlanadi
    return Tarmoq(lugat, oldingi, yashirin)


def rekurrent(lugat, yashirin=64, urug=1):
    """Rekurrent tarmoq yasaydi."""
    torch.manual_seed(urug)
    return Rekurrent(lugat, yashirin)


def parametrlar_soni(model):
    """Tarmoqdagi barcha vazn va siljishlar soni."""
    return sum(p.numel() for p in model.parameters())


def _xato(model, kirish, javob):
    """O'rtacha jarima: to'g'ri harfga berilgan ehtimol qancha kam bo'lsa,
    jarima shuncha katta."""
    chiqish = model(kirish)
    return nn.functional.cross_entropy(
        chiqish.reshape(-1, chiqish.shape[-1]), javob.reshape(-1),
        ignore_index=-1)


def perplexity(model, sozlar):
    """Model har bir harfda o'rtacha nechta variant orasida ikkilanadi."""
    with torch.no_grad():
        kirish, javob = model.misollar(sozlar)
        return round(math.exp(_xato(model, kirish, javob).item()))


def oqit(model, oquv, sinov, davrlar=5, qadam=0.01, har=1, guruh=64):
    """Tarmoqni o'qitadi, har `har` davrda perplexityni chiqaradi.

    Bir davr: barcha o'quv so'zlari bir marta ko'rib chiqiladi.
    """
    kirish, javob = model.misollar(oquv)
    # Adam gradient tushishning takomillashgan turi
    optimizator = torch.optim.Adam(model.parameters(), lr=qadam)
    tasodif = torch.Generator().manual_seed(1)
    print("davr  o'quv  sinov")
    print(0, perplexity(model, oquv), perplexity(model, sinov))
    for davr in range(1, davrlar + 1):
        tartib = torch.randperm(len(kirish), generator=tasodif)
        for i in range(0, len(kirish), guruh):
            tanlov = tartib[i:i + guruh]
            # 1) taxmin va jarima, 2) teskari tarqalish, 3) vaznlarni surish
            xato = _xato(model, kirish[tanlov], javob[tanlov])
            optimizator.zero_grad()
            xato.backward()
            optimizator.step()
        if davr % har == 0:
            print(davr, perplexity(model, oquv), perplexity(model, sinov))


def keyingi_harflar(model, boshi, soni=4):
    """`boshi` dan keyin eng ehtimolli harflar va ularning foizi."""
    with torch.no_grad():
        ehtimol = model.keyingi(raqamla(boshi, model.lugat))
    eng = torch.topk(ehtimol, soni)
    natija = []
    for p, i in zip(eng.values, eng.indices):
        harf = model.lugat[i]
        natija.append(("so'z oxiri" if harf == OXIR else harf,
                       round(100 * p.item())))
    return natija


def hosil_qil(model, soni, urug=1):
    """Tarmoqdan `soni` ta yangi so'z hosil qiladi."""
    tasodif = torch.Generator().manual_seed(urug)
    natija = []
    with torch.no_grad():
        for _ in range(soni):
            qator = []
            while len(qator) < 30:
                ehtimol = model.keyingi(qator)
                # Ehtimoli katta harf ko'proq tanlanadi
                i = torch.multinomial(ehtimol, 1, generator=tasodif).item()
                if i == 1:
                    break
                if i > 1:
                    qator.append(i)
            natija.append("".join(model.lugat[i] for i in qator))
    return natija


def kochirilgan(model, oquv):
    """Hosil qilingan 1000 ta so'zning necha foizi o'quv so'zlaridan olingan."""
    oquv = set(oquv)
    sozlar = hosil_qil(model, 1000)
    return round(sum(s in oquv for s in sozlar) / 10)
