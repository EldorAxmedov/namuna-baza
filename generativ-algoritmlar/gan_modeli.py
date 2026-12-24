"""«Generativ algoritmlar» darsligi, 6-mavzu: tayyor funksiyalar.

Amaliy mashg'ulotda bu faylni yozish yoki yodlash talab qilinmaydi:
undagi funksiyalar nomi bilan chaqiriladi. Fayl ichini ko'rish ixtiyoriy.
GAN ikki tarmoqdan iborat: generator tasodifiy sondan nuqta yasaydi,
diskriminator esa haqiqiy nuqtani yasalgan nuqtadan ajratishga o'rganadi.
Ma'lumot tekislikdagi 8 ta nuqtalar to'dasi, shu sababli natijani ko'z
bilan ko'rish va to'dalarni sanash oson.
"""

import math

import torch
from torch import nn

__all__ = ["markazlar", "haqiqiy_nuqtalar", "gan", "parametrlar_soni",
           "nuqtalar_yasa", "toda_hisobi", "hisobot", "qoplangan",
           "oqit", "sifat_qamrov"]

TODA = 8        # to'dalar soni, ular aylana bo'ylab teng joylashadi
RADIUS = 10     # aylana radiusi
YOYILISH = 0.3  # to'da ichidagi nuqtalarning markazdan yoyilishi
CHEGARA = 2     # markazdan 2 birlikdan uzoq nuqta hech bir to'daga kirmaydi
torch.set_num_threads(1)  # natija har bir kompyuterda bir xil bo'lishi uchun


def markazlar():
    """8 ta to'da markazi: 1-to'da o'ngda, keyingilari soat millariga
    teskari yo'nalishda."""
    burchaklar = [2 * math.pi * i / TODA for i in range(TODA)]
    return torch.tensor([[RADIUS * math.cos(b), RADIUS * math.sin(b)]
                         for b in burchaklar])


def haqiqiy_nuqtalar(soni=800, urug=0):
    """O'quv ma'lumoti: har bir nuqta tasodifiy to'da markazi atrofida."""
    tasodif = torch.Generator().manual_seed(urug)
    toda = torch.randint(0, TODA, (soni,), generator=tasodif)
    shovqin = torch.randn(soni, 2, generator=tasodif)
    return markazlar()[toda] + YOYILISH * shovqin


class Generator(nn.Module):
    """Ikki tasodifiy sonni tekislikdagi nuqtaga aylantiruvchi tarmoq."""

    def __init__(self, shovqin=2, yashirin=64):
        super().__init__()
        self.shovqin = shovqin
        self.tarmoq = nn.Sequential(
            nn.Linear(shovqin, yashirin), nn.ReLU(),
            nn.Linear(yashirin, yashirin), nn.ReLU(),
            nn.Linear(yashirin, 2))

    def forward(self, tasodifiy):
        return self.tarmoq(tasodifiy)


def gan(shovqin=2, yashirin=64, urug=1):
    """(generator, diskriminator) juftligi: urug' boshlang'ich vaznlarni
    belgilaydi."""
    torch.manual_seed(urug)
    generator = Generator(shovqin, yashirin)
    # Diskriminator nuqtani oladi va bitta son beradi:
    # musbat son «haqiqiy», manfiy son «yasalgan» degani
    diskriminator = nn.Sequential(
        nn.Linear(2, yashirin), nn.LeakyReLU(0.2),
        nn.Linear(yashirin, yashirin), nn.LeakyReLU(0.2),
        nn.Linear(yashirin, 1))
    return generator, diskriminator


def parametrlar_soni(model):
    """Tarmoqdagi barcha vazn va siljishlar soni."""
    return sum(p.numel() for p in model.parameters())


def nuqtalar_yasa(generator, soni=1000, urug=5):
    """Generator tasodifiy sonlardan yangi nuqtalar yasaydi."""
    tasodif = torch.Generator().manual_seed(urug)
    tasodifiy = torch.randn(soni, generator.shovqin, generator=tasodif)
    with torch.no_grad():
        return generator(tasodifiy)


def toda_hisobi(nuqtalar):
    """Har bir to'daga tushgan nuqtalar soni: oxirgi son to'dalar
    orasidagi nuqtalar."""
    masofa = torch.cdist(nuqtalar, markazlar())
    eng_yaqin, raqam = masofa.min(1)
    raqam[eng_yaqin > CHEGARA] = TODA  # hech bir to'daga yaqin emas
    return [int((raqam == i).sum()) for i in range(TODA + 1)]


def hisobot(nuqtalar):
    """To'dalar bo'yicha sanoqni ikki qatorda chiqaradi."""
    sanoq = toda_hisobi(nuqtalar)
    print("to'dalar:", *sanoq[:TODA])
    print("oraliq:", sanoq[TODA])


def qoplangan(nuqtalar, kam=20):
    """Kamida 20 ta nuqta tushgan to'dalar raqami (1 dan 8 gacha)."""
    sanoq = toda_hisobi(nuqtalar)[:TODA]
    return [i + 1 for i, s in enumerate(sanoq) if s >= kam]


def _aniqlik(diskriminator, haqiqiy, yasalgan):
    """Diskriminator to'g'ri ajratgan nuqtalar foizi."""
    with torch.no_grad():
        togri_h = (diskriminator(haqiqiy) > 0).float().mean()
        togri_y = (diskriminator(yasalgan) < 0).float().mean()
    return round(50 * float(togri_h + togri_y))


def oqit(generator, diskriminator, haqiqiy, qadamlar=3000, guruh=256,
         qadam=0.001, har=500, urug=3, chiqar=True):
    """Ikki tarmoqni navbatma-navbat o'qitadi, har 500 qadamda natija
    chiqaradi."""
    torch.manual_seed(urug)
    opt_g = torch.optim.Adam(generator.parameters(), lr=qadam,
                             betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(diskriminator.parameters(), lr=qadam,
                             betas=(0.5, 0.999))
    jarima = nn.BCEWithLogitsLoss()
    tarix = []
    if chiqar:
        print("qadam  aniqlik  to'dalar")
    for t in range(1, qadamlar + 1):
        # 1) Diskriminator: haqiqiy nuqtaga «1», yasalganiga «0» deyishga
        # o'rganadi, generator bu paytda o'zgarmaydi
        x = haqiqiy[torch.randint(0, len(haqiqiy), (guruh,))]
        soxta = generator(torch.randn(guruh, generator.shovqin)).detach()
        baho_h, baho_s = diskriminator(x), diskriminator(soxta)
        j_d = (jarima(baho_h, torch.ones_like(baho_h))
               + jarima(baho_s, torch.zeros_like(baho_s)))
        opt_d.zero_grad()
        j_d.backward()
        opt_d.step()
        # 2) Generator: diskriminator yasalgan nuqtaga «1» deyishi uchun
        # o'zgaradi, diskriminator bu paytda o'zgarmaydi
        baho = diskriminator(generator(torch.randn(guruh, generator.shovqin)))
        j_g = jarima(baho, torch.ones_like(baho))
        opt_g.zero_grad()
        j_g.backward()
        opt_g.step()
        # 3) Oraliq natija: aniqlik foizi va qoplangan to'dalar
        if t % har == 0:
            yangi = nuqtalar_yasa(generator)
            aniq = _aniqlik(diskriminator, haqiqiy, yangi)
            todalar = qoplangan(yangi)
            tarix.append((t, aniq, todalar))
            if chiqar:
                print(t, aniq, *todalar)
    return tarix


def sifat_qamrov(yasalgan, haqiqiy, radius=0.5):
    """Sifat: yasalgan nuqtalarning qancha foizi haqiqiy nuqta yonida.
    Qamrov: haqiqiy nuqtalarning qancha foizi yasalgan nuqta yonida."""
    masofa = torch.cdist(yasalgan, haqiqiy)
    sifat = (masofa.min(1).values <= radius).float().mean()
    qamrov = (masofa.min(0).values <= radius).float().mean()
    return round(100 * float(sifat)), round(100 * float(qamrov))
