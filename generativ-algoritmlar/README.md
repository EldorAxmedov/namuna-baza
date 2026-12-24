# «Generativ algoritmlar»

Papkada darslikdagi amaliy mashg'ulotlarning Google Colab fayllari joylashgan.
Fayl nomi mavzu raqamiga mos keladi.

| Mavzu | Colab fayli |
|---|---|
| 1. Generativ algoritmlarga kirish | [Colabda ochish](https://colab.research.google.com/github/EldorAxmedov/namuna-baza/blob/main/generativ-algoritmlar/01.ipynb) |
| 2. Ehtimollik modellari va generativ modellar asoslari | [Colabda ochish](https://colab.research.google.com/github/EldorAxmedov/namuna-baza/blob/main/generativ-algoritmlar/02.ipynb) |
| 3. Neyron tarmoqlar va Deep Learning asoslari | [Colabda ochish](https://colab.research.google.com/github/EldorAxmedov/namuna-baza/blob/main/generativ-algoritmlar/03.ipynb) |
| 4. Autoencoder va Representation Learning | [Colabda ochish](https://colab.research.google.com/github/EldorAxmedov/namuna-baza/blob/main/generativ-algoritmlar/04.ipynb) |
| 5. Variational Autoencoder (VAE) | [Colabda ochish](https://colab.research.google.com/github/EldorAxmedov/namuna-baza/blob/main/generativ-algoritmlar/05.ipynb) |
| 6. Generative Adversarial Networks (GAN) | [Colabda ochish](https://colab.research.google.com/github/EldorAxmedov/namuna-baza/blob/main/generativ-algoritmlar/06.ipynb) |

`maqollar.csv` faylida 4031 ta o'zbek maqoli bor. U UzbekProverbs-8.5K to'plamidan
([ruhilloalaev/proverb_Uzbek](https://huggingface.co/datasets/ruhilloalaev/proverb_Uzbek), CC BY 4.0) saralab
olingan. Batafsil: [DATA_SOURCES.md](../DATA_SOURCES.md).

`harf_modeli.py` (1-mavzu), `uzunlik_modeli.py` (2-mavzu), `neyron_modeli.py` (3-mavzu,
PyTorch), `autoencoder_modeli.py` (4-mavzu, PyTorch), `vae_modeli.py` (5-mavzu, PyTorch) va `gan_modeli.py` (6-mavzu, PyTorch) mashg'ulotlardagi tayyor modullar. Colab fayli ularni birinchi kod katagida avtomatik yuklab oladi, ichini
o'qish ixtiyoriy.

Keyingi mavzularning fayllari tayyor bo'lishi bilan qo'shib boriladi.

## Ishlash tartibi

1. Jadvaldagi havola ochiladi. Kodni bajarish uchun Google akkaunt kerak.
2. «File → Save a copy in Drive» buyrug'i bilan shaxsiy nusxa saqlanadi.
3. Kod kataklari yuqoridan pastga, ketma-ket bajariladi (Shift+Enter).
   Namunaviy o'quv bazasi birinchi kod katagida avtomatik yuklab olinadi.
4. Natijalar darslikdagi «Natija» bloklari bilan solishtiriladi.
