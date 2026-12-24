"""«Generativ algoritmlar» darsligi, 5-mavzu: tayyor funksiyalar.

Amaliy mashg'ulotda bu faylni yozish yoki yodlash talab qilinmaydi:
undagi funksiyalar nomi bilan chaqiriladi. Fayl ichini ko'rish ixtiyoriy.
Variatsion autoencoder (VAE) so'zni yashirin fazodagi nuqta emas, kichik
soha sifatida kodlaydi. Shu sababli tasodifiy koddan ham yangi so'z yasay
oladi.
"""

import csv
import random
import re

import torch
from torch import nn

__all__ = ["maqollardagi_sozlar", "ajrat", "harf_lugati", "raqamla",
           "vae", "parametrlar_soni", "oqit", "tikla", "tiklangan_foiz",
           "tasodifiy_sozlar", "haqiqiy_foiz", "oraliq_sozlar",
           "oraliq_foiz", "tarqoqlik"]

UZUN = 12      # so'z ko'pi bilan 12 harf bo'ladi
BOSH = "_"     # bo'sh joy belgisi: qisqa so'z shu belgi bilan to'ldiriladi
torch.set_num_threads(1)  # natija har bir kompyuterda bir xil bo'lishi uchun


def harflar(soz):
    """So'zni harflarga ajratadi: o', g', sh, ch bitta harf."""
    return re.findall(r"o'|g'|sh|ch|.", soz)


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
    random.Random(7).shuffle(sozlar)  # 4-mavzudagi bilan bir xil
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


class VAE(nn.Module):
    """Kodlovchi har bir so'z uchun normal taqsimotning o'rtacha qiymati
    va yoyilishini beradi, dekodlovchi shu taqsimotdan olingan nuqtadan
    so'zni tiklaydi."""

    def __init__(self, lugat, kod_hajmi, yashirin):
        super().__init__()
        self.lugat = lugat
        kirish = UZUN * len(lugat)  # har bir o'rin uchun har bir harf
        self.kodlovchi = nn.Sequential(nn.Linear(kirish, yashirin),
                                       nn.ReLU())
        self.ortacha = nn.Linear(yashirin, kod_hajmi)
        # Yoyilish logarifm ko'rinishida olinadi: u manfiy ham bo'la oladi
        self.log_yoyilish = nn.Linear(yashirin, kod_hajmi)
        self.dekodlovchi = nn.Sequential(
            nn.Linear(kod_hajmi, yashirin), nn.ReLU(),
            nn.Linear(yashirin, kirish))

    def kodla(self, qatorlar):
        # Har bir harf «bir joyi 1, qolgani 0» bo'lgan ro'yxatga aylanadi
        birlik = nn.functional.one_hot(qatorlar, len(self.lugat))
        h = self.kodlovchi(birlik.float().flatten(1))
        return self.ortacha(h), self.log_yoyilish(h)

    def dekodla(self, kodlar):
        chiqish = self.dekodlovchi(kodlar)
        return chiqish.view(-1, UZUN, len(self.lugat))

    def forward(self, qatorlar, tasodif=None):
        ortacha, log_yoyilish = self.kodla(qatorlar)
        # Qayta parametrlash: tasodifiy son alohida olinadi, yoyilishga
        # ko'paytiriladi va o'rtacha qiymatga qo'shiladi
        shovqin = torch.randn(ortacha.shape, generator=tasodif)
        nuqta = ortacha + torch.exp(log_yoyilish) * shovqin
        return self.dekodla(nuqta), ortacha, log_yoyilish


def vae(lugat, kod_hajmi=16, yashirin=128, urug=1):
    """Kod hajmi `kod_hajmi` bo'lgan VAE yasaydi."""
    torch.manual_seed(urug)  # boshlang'ich vaznlar tasodifiy, ammo takrorlanadi
    return VAE(lugat, kod_hajmi, yashirin)


def parametrlar_soni(model):
    """Tarmoqdagi barcha vazn va siljishlar soni."""
    return sum(p.numel() for p in model.parameters())


def _qatorlar(sozlar, lugat):
    return torch.tensor([raqamla(s, lugat) for s in sozlar])


def _jarimalar(model, qatorlar, tasodif):
    """So'z boshiga ikki jarima: tiklash xatosi va KL jarimasi."""
    chiqish, ortacha, log_yoyilish = model(qatorlar, tasodif)
    tiklash = nn.functional.cross_entropy(
        chiqish.reshape(-1, len(model.lugat)), qatorlar.reshape(-1),
        reduction="sum") / len(qatorlar)
    # Taqsimot standart normal taqsimotdan (o'rtachasi 0, yoyilishi 1)
    # qancha farq qiladi
    kl = 0.5 * (ortacha ** 2 + torch.exp(2 * log_yoyilish)
                - 1 - 2 * log_yoyilish).sum(1).mean()
    return tiklash, kl


def oqit(model, oquv, sinov, davrlar=30, kl=100, isinish=10, har=5,
         qadam=0.003, guruh=64):
    """VAEni o'qitadi, har `har` davrda natijani chiqaradi.

    Ustunlar: davr, aynan tiklangan o'quv va sinov so'zlari foizi,
    so'z boshiga KL jarimasi. kl KL jarimasining og'irligi foizda:
    100 to'liq VAE, 0 bo'lsa model oddiy autoencoderga aylanadi. Dastlabki
    `isinish` davrda og'irlik noldan kl gacha asta oshiriladi. har=0
    bo'lsa, hech narsa chiqarilmaydi.
    """
    qatorlar = _qatorlar(oquv, model.lugat)
    # Adam gradient tushishning takomillashgan turi
    optimizator = torch.optim.Adam(model.parameters(), lr=qadam)
    tasodif = torch.Generator().manual_seed(1)
    if har:
        print("davr  o'quv  sinov  KL")
    for davr in range(1, davrlar + 1):
        # KL og'irligi isinish davrlarida asta oshadi
        ogirlik = kl / 100 * (min(1.0, davr / isinish) if isinish else 1)
        tartib = torch.randperm(len(qatorlar), generator=tasodif)
        for i in range(0, len(qatorlar), guruh):
            t = tartib[i:i + guruh]
            tiklash, farq = _jarimalar(model, qatorlar[t], tasodif)
            xato = tiklash + ogirlik * farq
            optimizator.zero_grad()
            xato.backward()
            optimizator.step()
        if har and davr % har == 0:
            print(davr, tiklangan_foiz(model, oquv),
                  tiklangan_foiz(model, sinov), _kl(model, sinov))


def _kl(model, sozlar):
    with torch.no_grad():
        _, kl = _jarimalar(model, _qatorlar(sozlar, model.lugat),
                           torch.Generator().manual_seed(1))
    return round(kl.item())


def tikla(model, sozlar):
    """Har bir so'zni o'rtacha qiymatiga kodlab, undan qayta tiklaydi."""
    with torch.no_grad():
        ortacha, _ = model.kodla(_qatorlar(sozlar, model.lugat))
        chiqish = model.dekodla(ortacha)
    return [_soz(q, model.lugat) for q in chiqish.argmax(-1).tolist()]


def tiklangan_foiz(model, sozlar):
    """So'zlarning necha foizi aynan tiklangani."""
    natija = tikla(model, sozlar)
    togri = sum(t == s for t, s in zip(natija, sozlar))
    return round(100 * togri / len(sozlar))


def tasodifiy_sozlar(model, soni=6, urug=1):
    """Standart normal taqsimotdagi tasodifiy koddan yangi so'z yasaydi."""
    tasodif = torch.Generator().manual_seed(urug)
    with torch.no_grad():
        k = torch.randn(soni, model.ortacha.out_features, generator=tasodif)
        chiqish = model.dekodla(k)
    return [_soz(q, model.lugat) for q in chiqish.argmax(-1).tolist()]


def haqiqiy_foiz(model, sozlar, soni=1000):
    """Tasodifiy koddan yasalgan so'zlarning necha foizi `sozlar` da bor."""
    yangi = tasodifiy_sozlar(model, soni)
    bor = set(sozlar)
    return round(100 * sum(s in bor for s in yangi) / soni)


def oraliq_sozlar(model, birinchi, ikkinchi, qadamlar=6):
    """Ikki so'z kodlari orasidagi teng qadamli nuqtalardan so'z yasaydi."""
    with torch.no_grad():
        ortacha, _ = model.kodla(_qatorlar([birinchi, ikkinchi],
                                          model.lugat))
        ulush = torch.linspace(0, 1, qadamlar).unsqueeze(1)
        # Har bir qadamda birinchi koddan ikkinchisiga bir oz suriladi
        nuqtalar = (1 - ulush) * ortacha[0] + ulush * ortacha[1]
        chiqish = model.dekodla(nuqtalar)
    return [_soz(q, model.lugat) for q in chiqish.argmax(-1).tolist()]


def oraliq_foiz(model, juft_sozlar, sozlar, juftlar=200, urug=3):
    """Tasodifiy juftliklar orasidagi 4 ta oraliq nuqtadan chiqqan
    so'zlarning necha foizi `sozlar` da bor."""
    tasodif = random.Random(urug)
    bor = set(sozlar)
    jami = topildi = 0
    for _ in range(juftlar):
        a, b = tasodif.sample(juft_sozlar, 2)
        oraliq = oraliq_sozlar(model, a, b)[1:-1]  # chekkalari olinmaydi
        jami += len(oraliq)
        topildi += sum(s in bor for s in oraliq)
    return round(100 * topildi / jami)


def tarqoqlik(model, sozlar):
    """Kodlar qanchalik keng tarqalgan: o'rtacha qiymatlar yoyilishi
    (foizda, standart normal taqsimot yoyilishi 100 deb olinadi)."""
    with torch.no_grad():
        ortacha, _ = model.kodla(_qatorlar(sozlar, model.lugat))
    return round(100 * ortacha.std(0).mean().item())
